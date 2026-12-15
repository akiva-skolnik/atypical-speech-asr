#!/usr/bin/env python3
"""Labeling-app DB -> dataset rows {"audio": "<top>/<rel>", "sentence"} for build_clean_dataset.py --extra-jsonl.

Keeps rows with text that are not marked "not the speaker" or "skip". Clip paths in the DB are
"<top>/<rel>" (e.g. "whatsapp_2/202650/x.opus") and are resolved against the --source dirs (top = dir name).
Rows whose audio is already in the dataset under another name are dropped later by build_clean_dataset.py
(content check).

Example (run from the folder that holds the recordings):
  python labels_db_to_jsonl.py --labels-db ../speech-labeling-app/data/labels.db \
      --source whatsapp_1 --source whatsapp_2 --source phone_1 \
      --top whatsapp_1 --top whatsapp_2 --top phone_1 --out labels.jsonl
"""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels-db", required=True)
    p.add_argument("--source", action="append", required=True, help="Audio root; first match wins")
    p.add_argument("--out", required=True)
    p.add_argument("--top", action="append", default=[],
                   help="Merged DB only: keep rows whose top folder is one of these (e.g. whatsapp_5)")
    args = p.parse_args()

    sources = [Path(s) for s in args.source]
    stats = Counter()
    rows = []
    conn = sqlite3.connect(args.labels_db)
    for file, text, not_her, skip in conn.execute(
        "SELECT file, fix_text, not_her, skip FROM labels ORDER BY updated_at"
    ):
        text = (text or "").strip()
        if not_her:
            stats["not_her"] += 1
            continue
        if skip:
            stats["skip"] += 1
            continue
        if not text:
            stats["empty"] += 1
            continue
        rel = file.replace("\\", "/")
        head, _, rest = rel.partition("/")
        if args.top and head not in args.top:
            stats["other_top"] += 1
            continue
        for src in sources:
            if head == src.name and rest and (src / rest).is_file():  # merged DB: "<top>/<rel>"
                rows.append({"audio": rel, "sentence": text})
                stats[src.name] += 1
                break
            if (src / rel).is_file():
                rows.append({"audio": f"{src.name}/{rel}", "sentence": text})
                stats[src.name] += 1
                break
        else:
            stats["audio_not_found"] += 1
            print(f"audio not found in sources: {rel}")
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}; {dict(stats)}")


if __name__ == "__main__":
    main()
