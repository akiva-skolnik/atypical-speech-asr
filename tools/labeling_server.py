"""Round trip with the labeling server (the labeling master copy lives there).

    python tools/labeling_server.py pull      # stop the app, download its DB, start the app again
    python tools/labeling_server.py push      # upload only what changed (app, config, suggestions, new audio) + the DB
    python tools/labeling_server.py status

Uses your ssh alias and server folder from .env (SERVER_HOST, SERVER_DIR, SERVER_CONTAINER, SERVER_DOCKER_ARGS; see
tools/_env.py), and the labeling app at LABELING_APP. A weekly session: `pull` → `tools/phone_sync.py --server-db <the file pull printed>` → label → `push`.

Safety:
- The app is stopped before the DB is read or replaced, so SQLite has written everything into the one file.
- `pull` remembers the DB's checksum. `push` refuses to overwrite the server DB if it changed since (someone labeled
  there in between): pull again, or pass --force to discard those server-side changes. The old server DB is archived
  in data/archive/ on the server either way.
- Only files whose checksum differs are sent (slow upload); nothing on the server is deleted.
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _env  # noqa: E402

LAB = _env.LABELING_APP
DATA = os.path.join(LAB, "data")
STATE = os.path.join(DATA, ".server_state.json")
SSH = r"C:\Windows\System32\OpenSSH\ssh.exe" if os.path.exists(r"C:\Windows\System32\OpenSSH\ssh.exe") else "ssh"
CONTAINER = _env.SERVER_CONTAINER
RUN = (f"docker run {_env.SERVER_DOCKER_ARGS} --name {CONTAINER} --restart unless-stopped -d -p 8000:8000 "
       f"-v $(pwd)/audio:/app/audio -v $(pwd)/data:/app/data {CONTAINER}")
APP_FILES = ["Dockerfile", "requirements.txt", _env.LABELING_CONFIG]
DBN = _env.labels_db_name()  # e.g. labels.db


def ssh(a, cmd, stdin=None, binary=False, check=True):
    r = subprocess.run([SSH, a.host, f"cd {a.dir} && {cmd}"], input=stdin, capture_output=True)
    if check and r.returncode != 0:
        sys.exit(f"server: {cmd[:80]}… failed: {r.stderr.decode(errors='replace')[:400]}")
    return r.stdout if binary else r.stdout.decode("utf-8", errors="replace")


FP_SQL = ("SELECT file, coalesce(fix_text,''), coalesce(notes,''), not_her, skip, coalesce(updated_at,'') "
          "FROM labels ORDER BY file")


def fingerprint_local(path):
    """Hash of every label row: changes when a label is saved, not when SQLite merely rewrites the file."""
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    h = hashlib.md5(repr(c.execute(FP_SQL).fetchall()).encode("utf-8"))
    c.close()
    return h.hexdigest()


def fingerprint_remote(a):
    """The same hash of the server DB, computed with the app's own image (the server's Python has no sqlite3)."""
    code = (f"import sqlite3,hashlib\nc=sqlite3.connect('/d/{DBN}')\n"
            f"print(hashlib.md5(repr(c.execute({FP_SQL!r}).fetchall()).encode('utf-8')).hexdigest())\n")
    out = ssh(a, f"test -f data/{DBN} && docker run --rm -i -v $(pwd)/data:/d {CONTAINER} python - || true",
              stdin=code.encode("utf-8"))
    return out.strip().splitlines()[-1] if out.strip() else None


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stop(a):
    ssh(a, f"docker stop {CONTAINER} >/dev/null 2>&1; true")


def start(a, rebuild):
    if rebuild:
        print("rebuilding the app image (app or config changed)…")
        ssh(a, f"docker build -q -t {CONTAINER} . >/dev/null")
    ssh(a, f"docker rm -f {CONTAINER} >/dev/null 2>&1; {RUN} >/dev/null")
    code = ssh(a, "sleep 4; curl -s -o /dev/null -w '%{http_code}' localhost:8000/api/stats", check=False).strip()
    print("labeling app:", "running" if code == "200" else f"NOT answering (HTTP {code}); check `docker logs {CONTAINER}`")


def remote_db(a):
    """Downloads the server DB (+ its -wal if one was left) and returns a local one-file copy."""
    names = ssh(a, f"ls data/ | grep '^{DBN}'").split()
    tmp = tempfile.mkdtemp()
    for n in names:
        open(os.path.join(tmp, n), "wb").write(ssh(a, f"cat data/{n}", binary=True))
    one = os.path.join(tmp, "one.db")
    s, d = sqlite3.connect(os.path.join(tmp, DBN)), sqlite3.connect(one)
    s.backup(d)
    d.execute("PRAGMA journal_mode=delete")
    d.close()
    s.close()
    return tmp, one


def db_summary(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    n, last = c.execute("SELECT count(*), max(updated_at) FROM labels").fetchone()
    c.close()
    return f"{n} labels, last saved {last}"


def pull(a):
    stop(a)
    tmp, one = remote_db(a)
    out = os.path.join(DATA, f"labels_server_{datetime.date.today():%d-%m-%y}.db")
    shutil.copy2(one, out)
    shutil.rmtree(tmp, ignore_errors=True)
    json.dump({"fp": fingerprint_local(out), "pulled": datetime.datetime.now().isoformat(timespec="seconds"), "file": out},
              open(STATE, "w"), indent=1)
    print(f"server DB -> {os.path.relpath(out)} ({db_summary(out)})")
    if a.keep_stopped:
        print("the labeling app stays stopped until `push`")
    else:
        start(a, rebuild=False)
        print("note: labels saved on the server from now until `push` would block the push (it won't overwrite them)")
    print(f"next: python tools/phone_sync.py --server-db {os.path.relpath(out)}")


def push(a):
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    stop(a)
    now = fingerprint_remote(a)
    # Fine if the server's labels are what we last pulled/pushed, or already the same as the local master.
    if not a.force and now and now not in (st.get("fp"), fingerprint_local(os.path.join(DATA, DBN))):
        sys.exit("Labels on the server changed since your last `pull` (saved there in between). Run `pull` and sync\n"
                 "again, or `push --force` to replace them anyway (the old DB is archived on the server).")

    # What to send: app code, config, suggestions, the audio of every queue folder.
    cfg = json.load(open(os.path.join(LAB, _env.LABELING_CONFIG), encoding="utf-8"))
    local = {}
    for root, dirs, files in os.walk(os.path.join(LAB, "app")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            local[os.path.relpath(os.path.join(root, f), LAB).replace("\\", "/")] = os.path.join(root, f)
    for f in APP_FILES:
        local[f] = os.path.join(LAB, f)
    for f in os.listdir(DATA):
        if f.startswith("pseudo_labels_") and f.endswith(".csv"):
            local[f"data/{f}"] = os.path.join(DATA, f)
    for folder in cfg.get("queue_folders", []):
        for root, _, files in os.walk(os.path.join(LAB, "audio", folder)):
            for f in files:
                local[os.path.relpath(os.path.join(root, f), LAB).replace("\\", "/")] = os.path.join(root, f)
    remote = {}
    for line in ssh(a, "find app data audio " + " ".join(APP_FILES) +
                    " -type f -not -path '*/__pycache__/*' -print0 2>/dev/null | xargs -0 -r md5sum").splitlines():
        h, _, p = line.partition("  ")
        remote[p.strip()] = h
    changed = [p for p, src in sorted(local.items()) if remote.get(p) != md5_file(src)]
    rebuild = any(p.startswith("app/") or p in APP_FILES for p in changed)

    # The DB: a one-file snapshot of the local master.
    snap = os.path.join(DATA, "labels_for_server.db")
    if os.path.exists(snap):
        os.remove(snap)
    s, d = sqlite3.connect(os.path.join(DATA, DBN)), sqlite3.connect(snap)
    s.backup(d)
    d.execute("PRAGMA journal_mode=delete")
    d.close()
    s.close()

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in changed:
            t.add(local[p], arcname=p)
        t.add(snap, arcname=f"data/{DBN}")
    mb = buf.tell() / 1e6
    print(f"sending {len(changed)} changed files + the DB ({db_summary(snap)}): {mb:.1f} MB compressed…")
    for p in changed[:12]:
        print("  ", p)
    if len(changed) > 12:
        print(f"   … and {len(changed) - 12} more")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    ssh(a, f"mkdir -p data/archive && (test ! -f data/{DBN} || cp data/{DBN} data/archive/{DBN}_{stamp})"
           f" && rm -f data/{DBN}-wal data/{DBN}-shm && tar -xzf -", stdin=buf.getvalue())
    json.dump(dict(st, fp=fingerprint_local(snap), pushed=datetime.datetime.now().isoformat(timespec="seconds")), open(STATE, "w"), indent=1)
    start(a, rebuild)


def status(a):
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    print("container:", ssh(a, f"docker ps -a --filter name={CONTAINER} --format '{{{{.Status}}}}'").strip() or "none")
    fp = fingerprint_remote(a)
    print("server labels:", "unchanged since your last pull/push" if fp == st.get("fp") else "CHANGED since your last pull/push")
    print("last pull:", st.get("pulled"), " last push:", st.get("pushed"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pull", "push", "status"])
    ap.add_argument("--host", default=_env.SERVER_HOST, help="ssh host alias")
    ap.add_argument("--dir", default=_env.SERVER_DIR)
    ap.add_argument("--force", action="store_true", help="push even if the server DB changed since the last pull")
    ap.add_argument("--keep-stopped", action="store_true", help="pull: leave the labeling app stopped until push")
    a = ap.parse_args()
    {"pull": pull, "push": push, "status": status}[a.cmd](a)


if __name__ == "__main__":
    main()
