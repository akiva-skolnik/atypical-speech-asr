"""One command for a labeling session with new recordings from her phone.

    python tools/phone_sync.py --server-db apps/labeling_app/data/labels_DD-MM-YY.db [--backup] [--via adb]

Connect her phone by USB, unlock it and choose "File transfer" in the USB notification (no developer options or adb
needed; --via adb uses adb instead). Run from the repo root. It:
1. Adopts the labeling DB you copied from the server (--server-db) as the local master (the old one is archived).
2. Copies the app's own new recordings (keyboard / talk screen) into the phone_1 queue (tools/pull_app_recordings.py).
3. Copies WhatsApp voice notes from the newest week folders that we don't have yet.
4. Decides whose each note is, best source first:
   - the app's WhatsApp bridge logs WhatsApp's own "sent by me" flag for every note it sees
     (files/wa_notes.jsonl, from Dec 15): exact;
   - with --backup, the WhatsApp backup on the phone (msgstore.db.crypt15, decrypted with the key in WA_KEY_FILE): exact,
     and it adds chat names and context to the labeling cards;
   - otherwise the app's watcher guess (files/whatsapp/log.jsonl, ~97% right): used, but reported as unconfirmed.
   The speaker's notes go to a new folder DATA_ROOT/whatsapp_N (queued for labeling); the rest go to
   DATA_ROOT/not_her/whatsapp_N (kept locally, never uploaded).
5. Writes suggestions + confidence (the model on this computer via sherpa-onnx; the phone's own text if that fails),
   the chat on each card, and adds the folder to the labeling queue (the labeling app's config).
Settings (paths, app id, model) come from .env: see .env.example and tools/_env.py.
"""
import argparse
import base64
import bisect
import csv
import glob
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _env  # noqa: E402  (settings from .env)

ROOT = _env.DATA_ROOT            # whatsapp_N/, not_her/ (the labeling app keeps its own copy of the audio)
LAB = _env.LABELING_APP
# Paths on the phone, relative to its internal storage.
VOICE_NOTES = "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Voice Notes"
WA_BACKUP = "Android/media/com.whatsapp/WhatsApp/Databases"
APP = f"Android/data/{_env.APP_ID}/files"


class Phone:
    """Copies files from the phone: over USB file transfer (MTP, via tools/mtp.ps1) or adb."""

    def __init__(self, via):
        self.via = via
        self.adb = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe")

    def _adb(self, *args):
        r = subprocess.run([self.adb, "-d", *args], capture_output=True, env=dict(os.environ, MSYS_NO_PATHCONV="1"))
        if r.returncode != 0:
            raise FileNotFoundError(r.stderr.decode(errors="replace")[:200])
        return r.stdout.decode("utf-8", errors="replace")

    def _mtp(self, *args):
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            os.path.join(HERE, "mtp.ps1"), *args], capture_output=True)
        if r.returncode != 0:
            raise FileNotFoundError(r.stderr.decode("utf-8", errors="replace")[:300])
        return r.stdout.decode("utf-8", errors="replace").strip()

    def list(self, path):
        if self.via == "adb":
            return self._adb("shell", f"ls '/sdcard/{path}'").split()
        return json.loads(self._mtp("list", path.replace("/", "\\")) or "[]")

    def copy(self, path, names, dest):
        """Copies the named files of folder `path` into dest (all files if names is None)."""
        os.makedirs(dest, exist_ok=True)
        if self.via == "adb":
            for n in names if names is not None else self.list(path):
                self._adb("pull", f"/sdcard/{path}/{n}", os.path.join(dest, n))
        elif names is None or names:
            self._mtp("copy", path.replace("/", "\\"), dest, *(names or []))

    def read(self, path):
        """Text of one file, or None if it isn't there."""
        folder, name = path.rsplit("/", 1)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                self.copy(folder, [name], tmp)
            except FileNotFoundError:
                return None
            p = os.path.join(tmp, name)
            return open(p, encoding="utf-8").read() if os.path.exists(p) else None


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h


def wsl_path(p):
    p = os.path.abspath(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def transcribe(paths):
    """{name: (text, log-prob score)} with the night-3 model on the laptop (WSL + sherpa-onnx). Empty on failure."""
    if not paths:
        return {}
    tmp = tempfile.mkdtemp(prefix="sherpa_", dir=ROOT)
    try:
        for p in paths:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", p, "-ar", "16000", "-ac", "1",
                            os.path.join(tmp, os.path.basename(p).rsplit(".", 1)[0] + ".wav")], check=True)
        open(os.path.join(tmp, "list.txt"), "w").write("\n".join(os.path.basename(p) for p in paths))
        if not _env.SHERPA_MODEL:
            return {}
        script = os.path.join(HERE, "sherpa_transcribe.py")
        if _env.WSL_PYTHON:  # sherpa-onnx installed in WSL
            cmd = ["wsl", "-e", _env.WSL_PYTHON, wsl_path(script), wsl_path(_env.SHERPA_MODEL), wsl_path(tmp)]
        else:
            cmd = [sys.executable, script, _env.SHERPA_MODEL, tmp]
        r = subprocess.run(cmd, env=dict(os.environ, MSYS_NO_PATHCONV="1"))
        if r.returncode != 0:
            return {}
        texts = json.load(open(os.path.join(tmp, "out.json"), encoding="utf-8"))
        conf = json.load(open(os.path.join(tmp, "conf.json")))
        return {n: (texts[n], conf.get(n)) for n in texts}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def calibrated(raw, data_dir):
    """Turns sherpa's mean token log-prob into a 0–1 confidence by rank (the labeling queue sorts by it). With
    CONF_REFERENCE (a CSV of confidences from a full-model run) a clip at the 30th percentile gets that run's 30th
    percentile, so old and new clips share one scale; without it, the percentile itself."""
    ref = []
    p = _env.CONF_REFERENCE
    if p and os.path.exists(p):
        ref = sorted(float(r["confidence"]) for r in csv.DictReader(open(p, encoding="utf-8")) if r.get("confidence"))
    vals = sorted(v for v in raw.values() if v is not None)
    if not vals:
        return {}
    if not ref:
        ref = [i / 100 for i in range(101)]
    out = {}
    for n, v in raw.items():
        if v is not None:
            q = bisect.bisect_left(vals, v) / max(1, len(vals) - 1)
            out[n] = round(ref[min(len(ref) - 1, int(q * (len(ref) - 1)))], 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-db", help="labeling DB copied from the server (becomes the local master)")
    ap.add_argument("--backup", action="store_true", help="also use the phone's WhatsApp backup (exact + chat context)")
    ap.add_argument("--via", choices=["mtp", "adb"], default="mtp", help="USB file transfer (default) or adb")
    ap.add_argument("--weeks", type=int, default=3, help="how many of the newest week folders to scan (default 3)")
    a = ap.parse_args()
    phone = Phone(a.via)
    data = os.path.join(LAB, "data")
    db_path = os.path.join(data, _env.labels_db_name())

    # 1. DB from the server
    if a.server_db:
        os.makedirs(os.path.join(data, "archive"), exist_ok=True)
        if os.path.exists(db_path):
            shutil.copy2(db_path, os.path.join(data, "archive", "before_" + os.path.basename(a.server_db)))
        src = sqlite3.connect(a.server_db)
        for ext in ("", "-wal", "-shm"):
            if os.path.exists(db_path + ext):
                os.remove(db_path + ext)
        dst = sqlite3.connect(db_path)
        src.backup(dst)
        dst.close()
        print("DB: adopted", a.server_db)

    # 2. App recordings (only the new ones are copied)
    have = set(os.listdir(os.path.join(LAB, "audio", "phone_1"))) if os.path.isdir(os.path.join(LAB, "audio", "phone_1")) else set()
    on_phone = phone.list(f"{APP}/recordings")
    rec_tmp = tempfile.mkdtemp(prefix="rec_", dir=ROOT)
    phone.copy(f"{APP}/recordings", ["index.jsonl"] + [n for n in on_phone if n.endswith(".wav") and n not in have], rec_tmp)
    subprocess.run([sys.executable, os.path.join(HERE, "pull_app_recordings.py"), "--from-dir", rec_tmp], check=True)
    shutil.rmtree(rec_tmp, ignore_errors=True)

    # 3. WhatsApp voice notes we don't have yet (by name, then by content)
    local_names = {os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "whatsapp_*", "**", "*.opus"), recursive=True)
                   + glob.glob(os.path.join(ROOT, "not_her", "**", "*.opus"), recursive=True)}
    weeks = sorted(w for w in phone.list(VOICE_NOTES) if w.isdigit())[-a.weeks:]
    stage = tempfile.mkdtemp(prefix="wa_sync_", dir=ROOT)
    for w in weeks:
        names = [n for n in phone.list(f"{VOICE_NOTES}/{w}") if n.endswith(".opus") and n not in local_names]
        phone.copy(f"{VOICE_NOTES}/{w}", names, os.path.join(stage, w))
    known = {digest(p, "md5").hexdigest() for p in glob.glob(os.path.join(ROOT, "whatsapp_*", "**", "*.opus"), recursive=True)
             + glob.glob(os.path.join(ROOT, "not_her", "**", "*.opus"), recursive=True)}
    new = [p for p in glob.glob(os.path.join(stage, "*", "*.opus")) if digest(p, "md5").hexdigest() not in known]
    print(f"WhatsApp: {len(new)} new voice notes in weeks {weeks}")

    # 4. Whose is each note?
    exact = {}  # sha256 hex -> from_me (bridge)
    text = phone.read(f"{APP}/wa_notes.jsonl")
    if text is None and a.via == "adb":  # before Dec 15 the list was in app-private storage
        try:
            text = phone._adb("shell", f"run-as {_env.APP_ID} cat files/wa/notes.jsonl")
        except FileNotFoundError:
            text = None
    for line in (text or "").splitlines():
        if line.strip().startswith("{"):
            r = json.loads(line)
            exact[r["sha256"]] = bool(r["from_me"])
    watcher = {}
    for line in (phone.read(f"{APP}/whatsapp/log.jsonl") or "").splitlines():
        if line.strip().startswith("{"):
            r = json.loads(line)
            if r.get("event") == "voice_note":
                watcher[r["file"]] = r
    backup, msgstore = {}, None
    if a.backup:
        enc = os.path.join(ROOT, "msgstore_latest.db.crypt15")
        msgstore = os.path.join(ROOT, "msgstore_latest.db")
        phone.copy(WA_BACKUP, ["msgstore.db.crypt15"], ROOT)
        shutil.move(os.path.join(ROOT, "msgstore.db.crypt15"), enc)
        key = open(_env.WA_KEY_FILE).read().strip()
        subprocess.run([_env.WADECRYPT, key, enc, msgstore], check=True, capture_output=True)
        meta = os.path.join(stage, "meta.csv")
        subprocess.run([sys.executable, os.path.join(HERE, "whatsapp_db_match.py"), "--db", msgstore, "--root", stage,
                        "--out", meta], check=True)
        for r in csv.DictReader(open(meta, encoding="utf-8")):
            backup[r["sha256_b64"]] = r["direction"] == "sent"

    nums = [int(d.split("_")[1]) for d in os.listdir(ROOT) if d.startswith("whatsapp_") and d.split("_")[1].isdigit()]
    top = f"whatsapp_{max(nums + [0]) + 1}"
    counts = {"hers_exact": 0, "hers_backup": 0, "hers_unconfirmed": 0, "not_her": 0, "unknown": 0}
    for p in new:
        name, week = os.path.basename(p), os.path.basename(os.path.dirname(p))
        sha_hex = digest(p, "sha256").hexdigest()
        sha_b64 = base64.b64encode(bytes.fromhex(sha_hex)).decode()
        if sha_hex in exact:
            hers, how = exact[sha_hex], "exact"
        elif sha_b64 in backup:
            hers, how = backup[sha_b64], "backup"
        elif name in watcher:
            hers, how = bool(watcher[name].get("hers")), "unconfirmed"
        else:
            hers, how = None, "unknown"
        if hers:
            dst = os.path.join(ROOT, top, week, name)
            counts["hers_" + how] += 1
        else:
            dst = os.path.join(ROOT, "not_her", top, ("unknown" if hers is None else week), name)
            counts["not_her" if hers is False else "unknown"] += 1
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
    shutil.rmtree(stage, ignore_errors=True)
    hers_files = sorted(glob.glob(os.path.join(ROOT, top, "*", "*.opus")))
    print("sorted:", counts)
    if hers_files:
        print(f"  her notes -> {top}; the others -> not_her/{top} ('unknown' = no source could tell)")
        # 5. Suggestions, confidence, chat, queue
        shutil.copytree(os.path.join(ROOT, top), os.path.join(LAB, "audio", top), dirs_exist_ok=True)
        tx = transcribe(hers_files)
        if not tx:
            print("  laptop transcription failed: suggestions from the phone's own text, no confidence")
        conf = calibrated({n: s for n, (_, s) in tx.items()}, data)
        with open(os.path.join(data, f"pseudo_labels_{top}.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "finetuned", "confidence", "source"])
            w.writeheader()
            for p in hers_files:
                n = os.path.basename(p)
                w.writerow({"file": n, "finetuned": tx.get(n, (watcher.get(n, {}).get("text") or "", None))[0],
                            "confidence": conf.get(n, ""), "source": ""})
        cfg_path = os.path.join(LAB, _env.LABELING_CONFIG)
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        if top not in cfg["queue_folders"]:
            i = cfg["queue_folders"].index("phone_1") if "phone_1" in cfg["queue_folders"] else len(cfg["queue_folders"])
            cfg["queue_folders"].insert(i, top)
        rel = f"./data/pseudo_labels_{top}.csv"
        if rel not in cfg["suggestions_path"]:
            cfg["suggestions_path"].insert(0, rel)
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        if msgstore:  # chat names, context and items in the DB, from the backup
            extra = (["--contacts", _env.WA_CONTACTS] if _env.WA_CONTACTS else []) + (["--vcf", _env.WA_VCF] if _env.WA_VCF else [])
            subprocess.run([sys.executable, os.path.join(HERE, "wa_meta_to_labels_db.py"), "--msgstore", msgstore,
                            "--labels-db", db_path, "--audio-root", os.path.join(LAB, "audio"), *extra], check=True)
        else:  # the chat each note was recorded in, from the phone's watcher log
            c = sqlite3.connect(db_path)
            if c.execute("SELECT 1 FROM sqlite_master WHERE name='wa_meta'").fetchone():
                rows = []
                for p in hers_files:
                    n, wk = os.path.basename(p), os.path.basename(os.path.dirname(p))
                    chat = (watcher.get(n, {}).get("chat") or "").strip("‎‏‪‬ ")
                    if chat:
                        rows.append((f"{top}/{wk}/{n}", "sent", chat))
                c.executemany("INSERT OR IGNORE INTO wa_meta (file, direction, chat_name) VALUES (?, ?, ?)", rows)
                c.commit()
            c.close()
        print(f"  queue: {len(hers_files)} notes in {top} (suggestions + confidence in pseudo_labels_{top}.csv)")
    else:
        shutil.rmtree(os.path.join(ROOT, top), ignore_errors=True)
        print("  no new notes of hers")

    print("\nnext: label, then `python tools/labeling_server.py push` (or restart the local labeling app)")

if __name__ == "__main__":
    main()
