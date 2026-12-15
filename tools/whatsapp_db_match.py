"""Match local WhatsApp audio files to a decrypted msgstore.db (chat, sender, sent/received).

Decrypt first:  wadecrypt <64-hex-key> msgstore.db.crypt15 msgstore.db   (pip install wa-crypt-tools)

Usage:
  python tools/whatsapp_db_match.py --db msgstore.db --root .. --out data/whatsapp_meta.csv

Matches by SHA-256 (WhatsApp stores base64 sha256 in message_media.file_hash), so renamed or
moved files still match; falls back to the PTT-...opus filename when the hash is missing.
"""
import argparse, base64, csv, hashlib, sqlite3, sys
from pathlib import Path

AUDIO_EXT = {".opus", ".ogg", ".m4a", ".aac", ".mp3", ".amr"}

Q = """
SELECT m._id, m.from_me, m.timestamp, m.message_type,
       cj.raw_string AS chat_jid, c.subject AS chat_name,
       sj.raw_string AS sender_jid,
       mm.file_path, mm.file_hash, mm.media_duration
FROM message m
JOIN message_media mm ON mm.message_row_id = m._id
JOIN chat c ON c._id = m.chat_row_id
JOIN jid cj ON cj._id = c.jid_row_id
LEFT JOIN jid sj ON sj._id = m.sender_jid_row_id
WHERE m.message_type = 2
"""


def sha256_b64(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--root", required=True, help="folder to scan recursively for audio files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-dir", action="append", default=[], help="path substring to skip (repeatable)")
    a = ap.parse_args()

    db = sqlite3.connect(a.db)
    rows = [dict(zip([d[0] for d in cur.description], r)) for cur in [db.execute(Q)] for r in cur]
    by_hash = {r["file_hash"]: r for r in rows if r["file_hash"]}
    by_name = {Path(r["file_path"]).name: r for r in rows if r["file_path"]}

    root = Path(a.root).resolve()
    files = [p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT
             and not any(s in str(p) for s in a.skip_dir)]
    out = []
    n_hash = n_name = 0
    for p in files:
        h = sha256_b64(p)
        r, how = by_hash.get(h), "hash"
        if r is None:
            r, how = by_name.get(p.name), "name"
        if r is None:
            how = ""
        else:
            n_hash += how == "hash"
            n_name += how == "name"
        r = r or {}
        is_group = (r.get("chat_jid") or "").endswith("@g.us")
        out.append({
            "file": p.relative_to(root).as_posix(),
            "match": how,
            "direction": "" if not r else ("sent" if r["from_me"] else "received"),
            "chat_jid": r.get("chat_jid", ""),
            "chat_name": r.get("chat_name") or "",
            # in 1:1 chats the sender of a received message is the chat itself
            "sender_jid": "me" if r.get("from_me") else (r.get("sender_jid") or ("" if is_group else r.get("chat_jid", ""))),
            "timestamp_ms": r.get("timestamp", ""),
            "duration_s": r.get("media_duration", ""),
            "wa_path": r.get("file_path", ""),
            "sha256_b64": h,
        })

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"{len(files)} files, matched {n_hash} by hash + {n_name} by name, "
          f"{len(files) - n_hash - n_name} unmatched -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
