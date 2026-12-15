"""Add WhatsApp metadata (chat, sender, sent/received, context...) to the labeling-app DB.

Additive: registers audio files under --audio-root that are not yet items (same as the app's
scan_audio), upserts a separate `wa_meta` table (one row per item file) and fills items.duration
only where it is NULL. Never deletes or changes labels. Only voice notes ("WhatsApp Voice Notes")
are matched; "WhatsApp Audio" (shared audio files) is ignored, except in --her-forward-chat groups
(where someone forwards the speaker's notes as audio files): those get direction='her_forward'.
When one audio file appears in several messages, her own sent copy wins.

The backup must come from the speaker's phone, so direction='sent' means the speaker recorded it.
Contact names are not in msgstore.db; put them in --contacts (CSV: phone,name). A template with
every phone that has voice notes is written there if the file doesn't exist yet.

  python tools/wa_meta_to_labels_db.py --msgstore msgstore.db \
      --labels-db apps/labeling_app/data/labels_all.db --audio-root apps/labeling_app/audio \
      --contacts data/wa_contacts.csv
"""
import argparse, base64, csv, hashlib, json, sqlite3, subprocess, sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ISRAEL = timezone(timedelta(hours=2))  # display only; DST ignored (±1h)
CONTEXT_N = 3            # previous messages from the other side (texts + voice notes)
CONTEXT_WINDOW_MS = 2 * 3600 * 1000

SCHEMA = """
CREATE TABLE IF NOT EXISTS wa_meta (
  file TEXT PRIMARY KEY,
  sha256 TEXT,            -- base64 sha256 of the audio file (same as WhatsApp file_hash)
  matched INTEGER,        -- 1 if found in msgstore.db
  direction TEXT,         -- sent (= the speaker's phone recorded it) / received
  chat_type TEXT,         -- private / group / newsletter
  chat_jid TEXT,
  chat_name TEXT,         -- group subject, or contact name / phone for private chats
  sender_phone TEXT,      -- received only; @lid resolved to phone where possible
  sender_name TEXT,       -- from --contacts
  wa_time TEXT,           -- ISO local time (UTC+2)
  wa_duration REAL,
  forwarded INTEGER,
  reply_to_text TEXT,     -- text of the message this voice note replied to (quoted)
  context TEXT,           -- JSON list, last few messages *from others* before it in the same chat:
                          -- {who,t,text} or {who,t,wa_file,dur,audio}; audio = item file if we have it
  key_id TEXT             -- WhatsApp message id
)"""


def sha256_b64(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def probe_duration(p: Path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", str(p)], capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:
        return None


def norm_phone(t: str) -> str:
    d = "".join(ch for ch in t if ch.isdigit())
    return "972" + d[1:] if d.startswith("0") else d


def read_vcf(path) -> dict:
    """phone (972...) -> name from a contacts .vcf (v2.1 quoted-printable or v3)."""
    import quopri
    raw = open(path, encoding="utf-8", errors="replace").read()  # universal newlines
    out = {}
    for card in raw.split("BEGIN:VCARD")[1:]:
        lines, buf = [], ""
        for ln in card.splitlines():
            if buf:
                ln, buf = buf + ln, ""
            if "QUOTED-PRINTABLE" in ln and ln.endswith("="):
                buf = ln[:-1]
                continue
            lines.append(ln)
        name, phones = "", []
        for ln in lines:
            key, _, val = ln.partition(":")
            if key.split(";")[0] == "FN":
                name = (quopri.decodestring(val.encode()).decode("utf-8", "replace")
                        if "QUOTED-PRINTABLE" in key else val).strip()
            elif key.split(";")[0] == "TEL":
                phones.append(norm_phone(val))
        for ph in phones:
            if name and ph:
                out.setdefault(ph, name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msgstore", required=True)
    ap.add_argument("--labels-db", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--contacts", default="data/wa_contacts.csv")
    ap.add_argument("--her-forward-chat", action="append", default=[],
                    help="group whose audio is the speaker's notes forwarded by someone else (repeatable)")
    ap.add_argument("--vcf", help="contacts export (.vcf); names in --contacts override it")
    a = ap.parse_args()

    wa = sqlite3.connect(a.msgstore)
    # jid row id -> phone-style jid (resolve @lid via jid_map)
    jids = {i: (raw, server) for i, raw, server in wa.execute("SELECT _id, raw_string, server FROM jid")}
    lid2pn = dict(wa.execute("SELECT lid_row_id, jid_row_id FROM jid_map"))

    def phone(jid_id):
        if jid_id is None:
            return ""
        jid_id = lid2pn.get(jid_id, jid_id)
        raw = jids.get(jid_id, ("", ""))[0] or ""
        return raw.split("@")[0] if raw.endswith("@s.whatsapp.net") else raw

    contacts_path = Path(a.contacts)
    names = read_vcf(a.vcf) if a.vcf else {}
    if contacts_path.exists():
        for r in csv.DictReader(open(contacts_path, encoding="utf-8-sig")):
            if r.get("name"):
                names[r["phone"].strip().lstrip("+")] = r["name"].strip()

    msgs = wa.execute("""
        SELECT m._id, m.chat_row_id, m.from_me, m.timestamp, m.key_id, m.sender_jid_row_id,
               c.jid_row_id, c.subject, mm.file_hash, mm.media_duration,
               COALESCE(f.forward_score, 0), q.text_data
        FROM message m
        JOIN message_media mm ON mm.message_row_id = m._id
        JOIN chat c ON c._id = m.chat_row_id
        LEFT JOIN message_forwarded f ON f.message_row_id = m._id
        LEFT JOIN message_quoted q ON q.message_row_id = m._id
        WHERE m.message_type = 2 AND mm.file_hash IS NOT NULL
          AND (mm.file_path LIKE '%WhatsApp Voice Notes%'
               OR c.subject IN ({}))""".format(",".join("?" * len(a.her_forward_chat))),
        a.her_forward_chat).fetchall()
    by_hash = {}
    for r in sorted(msgs, key=lambda r: (r[2], r[7] not in a.her_forward_chat)):  # sent last = wins
        by_hash[r[8]] = r

    hash2file = {}  # filled below: WhatsApp file_hash -> labeling-app item file

    def context(chat_id, ts, chat_jid_id):
        """Messages from the other side only (her own texts are noise): texts and voice notes."""
        rows = wa.execute("""SELECT m.sender_jid_row_id, m.timestamp, m.message_type, m.text_data,
                   mm.file_path, mm.file_hash, mm.media_duration
            FROM message m LEFT JOIN message_media mm ON mm.message_row_id = m._id
            WHERE m.chat_row_id=? AND m.from_me=0 AND m.timestamp<? AND m.timestamp>?
              AND ((m.message_type=0 AND m.text_data IS NOT NULL AND m.text_data<>'')
                   OR (m.message_type=2 AND mm.file_path LIKE '%Voice Notes%'))
            ORDER BY m.timestamp DESC LIMIT ?""",
            (chat_id, ts, ts - CONTEXT_WINDOW_MS, CONTEXT_N)).fetchall()
        out = []
        for sj, t, mtype, txt, fpath, fhash, dur in reversed(rows):
            ph = phone(sj or chat_jid_id)  # 1:1 chats store sender 0/NULL
            e = {"who": names.get(ph) or ph or "?",
                 "t": datetime.fromtimestamp(t / 1000, ISRAEL).strftime("%H:%M")}
            if mtype == 2:
                e.update(wa_file=Path(fpath).name, dur=dur, audio=hash2file.get(fhash))
            else:
                e["text"] = txt.strip()[:300]
            out.append(e)
        return json.dumps(out, ensure_ascii=False) if out else None

    # contacts template: every phone with voice notes, so names can be filled by hand
    if not contacts_path.exists():
        counts = {}
        for r in msgs:
            chat_raw, server = jids.get(r[6], ("", ""))
            if server == "g.us":
                p = phone(r[5]) if not r[2] else None
            else:
                p = phone(r[6])
            if p:
                counts[p] = counts.get(p, 0) + 1
        contacts_path.parent.mkdir(parents=True, exist_ok=True)
        with open(contacts_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["phone", "name", "voice_notes"])
            for p, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                w.writerow([p, "", n])
        print(f"wrote contacts template {contacts_path} ({len(counts)} numbers) - fill the name column",
              file=sys.stderr)

    ldb = sqlite3.connect(a.labels_db)
    ldb.execute(SCHEMA)
    root = Path(a.audio_root)
    app_exts = {".opus", ".wav", ".mp3", ".m4a", ".flac", ".ogg"}  # = app AUDIO_EXTS
    new_items = [(p.relative_to(root).as_posix(), None, None) for p in root.rglob("*")
                 if p.suffix.lower() in app_exts]
    before = ldb.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    with ldb:
        ldb.executemany("INSERT OR IGNORE INTO items (file, duration, disagreement) VALUES (?, ?, ?)", new_items)
    added = ldb.execute("SELECT COUNT(*) FROM items").fetchone()[0] - before
    items = ldb.execute("SELECT file, duration FROM items").fetchall()
    hashes = {f: sha256_b64(root / f) for f, _ in items if (root / f).exists()}
    for f in sorted(hashes, key=lambda f: f.startswith("whatsapp_1/")):  # prefer non-duplicate folders
        hash2file.setdefault(hashes[f], f)
    rows, durs, n_match = [], [], 0
    for file, dur in items:
        p = root / file
        if file not in hashes:
            continue
        h = hashes[file]
        r = by_hash.get(h)
        if dur is None:
            d = r[9] if r and r[9] else probe_duration(p)
            if d:
                durs.append((d, file))
        if not r:
            rows.append((file, h, 0) + (None,) * 12)
            continue
        n_match += 1
        (_id, chat_id, from_me, ts, key_id, sender_id, chat_jid_id, subject, _, wdur, fwd, quoted) = r
        chat_raw, server = jids.get(chat_jid_id, ("", ""))
        ctype = {"g.us": "group", "newsletter": "newsletter"}.get(server, "private")
        if ctype == "private":
            cphone = phone(chat_jid_id)
            chat_name = names.get(cphone) or cphone
            sender = "" if from_me else cphone
        else:
            chat_name = subject or chat_raw
            sender = "" if from_me else phone(sender_id)
        direction = ("sent" if from_me else
                     "her_forward" if subject in a.her_forward_chat else "received")
        rows.append((file, h, 1, direction, ctype, chat_raw, chat_name,
                     sender, names.get(sender, "") if sender else "",
                     datetime.fromtimestamp(ts / 1000, ISRAEL).strftime("%Y-%m-%d %H:%M"),
                     wdur, 1 if fwd else 0, (quoted or "").strip()[:300] or None,
                     context(chat_id, ts, chat_jid_id), key_id))
    with ldb:
        ldb.executemany(f"INSERT OR REPLACE INTO wa_meta VALUES ({','.join('?' * 15)})", rows)
        ldb.executemany("UPDATE items SET duration=? WHERE file=? AND duration IS NULL", durs)
    print(f"{added} new items, {len(items)} items, {len(rows)} with audio, {n_match} matched to WhatsApp, "
          f"{len(durs)} durations filled", file=sys.stderr)


if __name__ == "__main__":
    main()
