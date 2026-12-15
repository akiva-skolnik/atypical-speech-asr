"""Pull her phone-app recordings (keyboard dictation) into the labeling app.

Copies new WAVs from the phone (adb) to apps/labeling_app/audio/<folder>/ and appends them to
apps/labeling_app/data/pseudo_labels_<folder>.csv (file, finetuned, confidence, source, chat), the suggestions
file the labeling app reads. Already-pulled files are skipped, so it can be re-run any time.

    python tools/pull_app_recordings.py [--folder phone_1] [--adb <path>]
"""
import argparse, csv, sys, json, os, shutil, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _env  # noqa: E402

LAB = _env.LABELING_APP
REMOTE = f"/sdcard/Android/data/{_env.APP_ID}/files/recordings"
COLS = ["file", "finetuned", "confidence", "source", "chat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="phone_1")
    ap.add_argument("--from-dir", help="read index.jsonl + WAVs from this local copy instead of adb (tools/phone_sync.py)")
    ap.add_argument("--adb", default=os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe"))
    a = ap.parse_args()
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    adb = lambda *x, **k: subprocess.run([a.adb, *x], check=True, env=env, **k)

    audio_dir = os.path.join(LAB, "audio", a.folder)
    csv_path = os.path.join(LAB, "data", f"pseudo_labels_{a.folder}.csv")
    os.makedirs(audio_dir, exist_ok=True)
    rows = {}
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            rows = {r["file"]: r for r in csv.DictReader(f)}

    if a.from_dir:
        index = open(os.path.join(a.from_dir, "index.jsonl"), encoding="utf-8").read()
    else:
        index = adb("shell", "cat", f"{REMOTE}/index.jsonl", capture_output=True).stdout.decode("utf-8")
    new = 0
    with tempfile.TemporaryDirectory() as tmp:
        for line in index.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            name = r["file"]
            dst = os.path.join(audio_dir, name)
            if not os.path.exists(dst):
                if a.from_dir:
                    if not os.path.exists(os.path.join(a.from_dir, name)):
                        continue  # not copied (yet): next sync
                    shutil.copy2(os.path.join(a.from_dir, name), dst)
                else:
                    adb("pull", f"{REMOTE}/{name}", os.path.join(tmp, name), capture_output=True)
                    shutil.move(os.path.join(tmp, name), dst)
                new += 1
            old = rows.get(name, {})
            rows[name] = {"file": name, "finetuned": r.get("text", ""), "confidence": old.get("confidence", ""),
                          "source": r.get("source", ""), "chat": r.get("chat") or old.get("chat", "")}

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for name in sorted(rows):
            w.writerow({c: rows[name].get(c, "") for c in COLS})
    print(f"{new} new recordings -> {audio_dir}; {len(rows)} rows in {csv_path}")
    print("Restart the labeling app to load them (and copy audio + CSV to the server).")


if __name__ == "__main__":
    main()
