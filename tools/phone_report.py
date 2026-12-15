"""How the app did on her phone, per day: WhatsApp transcripts (reply / plain / missed) and keyboard / talk use.

    python tools/phone_report.py [--days 14] [--via adb]

Her phone on USB in "File transfer" mode (no adb needed). Reads the app's own logs only; nothing is changed.
- WhatsApp: every note the app judged hers (or the bridge confirmed), and what happened to its transcript:
  reply = posted under the note by the bridge; plain = typed into the chat (fallback); missed = never posted.
- Notes the app judged NOT hers are counted too (most are other people's; a few may be hers that the guess missed).
- Keyboard / talk: recordings per day and per app, and how many came out empty.
"""
import argparse
import collections
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_sync import APP, Phone  # noqa: E402


def day(ms):
    return datetime.datetime.fromtimestamp(ms / 1000).strftime("%m-%d %a")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--via", choices=["mtp", "adb"], default="mtp")
    a = ap.parse_args()
    phone = Phone(a.via)
    since = (datetime.datetime.now() - datetime.timedelta(days=a.days)).timestamp() * 1000

    rows = [json.loads(l) for l in (phone.read(f"{APP}/whatsapp/log.jsonl") or "").splitlines() if l.strip().startswith("{")]
    by_file = collections.defaultdict(list)
    for r in rows:
        if r.get("file"):
            by_file[r["file"]].append(r)
    wa = collections.defaultdict(collections.Counter)
    for f, evs in by_file.items():
        note = next((e for e in evs if e["event"] == "voice_note"), None)
        if not note or note["time"] < since:
            continue
        kinds = {e["event"] for e in evs}
        d = day(note["time"])
        if not note.get("hers") and "hers_by_bridge" not in kinds:
            wa[d]["not hers"] += 1
            continue
        wa[d]["hers"] += 1
        wa[d]["reply" if "bridge_sent" in kinds else "plain" if "tx_sent" in kinds else "missed"] += 1
        if "hers_by_bridge" in kinds:
            wa[d]["found by bridge"] += 1

    print("WhatsApp voice notes (her = judged hers or confirmed by the bridge)")
    print(f"  {'day':10} {'hers':>5} {'reply':>6} {'plain':>6} {'missed':>7} {'not hers':>9}")
    for d in sorted(wa):
        c = wa[d]
        extra = f"  ({c['found by bridge']} found by the bridge)" if c["found by bridge"] else ""
        print(f"  {d:10} {c['hers']:>5} {c['reply']:>6} {c['plain']:>6} {c['missed']:>7} {c['not hers']:>9}{extra}")
    fails = collections.Counter(str(r.get("code")) + " " + (r.get("resp") or "")[:40].strip()
                                for r in rows if r["event"] == "bridge_failed" and r["time"] >= since)
    if fails:
        print("  bridge failures:", dict(fails.most_common(3)))
    restarts = [day(r["time"]) + " " + datetime.datetime.fromtimestamp(r["time"] / 1000).strftime("%H:%M")
                for r in rows if r["event"] == "bridge_exited" and r["time"] >= since]
    if restarts:
        print("  bridge restarts after a crash/unlink:", restarts[-5:])

    recs = [json.loads(l) for l in (phone.read(f"{APP}/recordings/index.jsonl") or "").splitlines() if l.strip().startswith("{")]
    kb = collections.defaultdict(collections.Counter)
    apps = collections.Counter()
    for r in recs:
        if r.get("time", 0) < since:
            continue
        src = r.get("source", "")
        d = day(r["time"])
        kind = "talk" if src.startswith("talk") else "keyboard"
        kb[d][kind] += 1
        if src.endswith(":empty") or not r.get("text"):
            kb[d]["empty"] += 1
        if kind == "keyboard":
            apps[src.replace("keyboard:", "").replace(":empty", "").split(".")[-1]] += 1
    print("\nApp recordings (keyboard dictation / talk screen)")
    print(f"  {'day':10} {'keyboard':>9} {'talk':>5} {'empty':>6}")
    for d in sorted(kb):
        c = kb[d]
        print(f"  {d:10} {c['keyboard']:>9} {c['talk']:>5} {c['empty']:>6}")
    if apps:
        print("  keyboard by app:", dict(apps.most_common(8)))


if __name__ == "__main__":
    main()
