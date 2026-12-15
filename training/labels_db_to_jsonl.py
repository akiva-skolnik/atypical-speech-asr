#!/usr/bin/env python3
"""Labeling-app DB -> dataset rows {"audio": "<top>/<rel>", "sentence"} for build_clean_dataset.py --extra-jsonl.

Keeps rows with text that are not marked "not her" or "skip". App paths are relative to an audio
root without the top folder (old per-folder DBs) or start with it (merged labels_all.db:
"whatsapp_6/..."); either way they are resolved against the --source dirs (top = dir name).

Merged DB (run from the folder that holds the recordings):
  python scripts/training/labels_db_to_jsonl.py --labels-db scripts/apps/labeling_app/data/labels_all.db \
      --source whatsapp_5 --source whatsapp_6 --source whatsapp_7 --source whatsapp_8 \
      --top whatsapp_5 --top whatsapp_6 --top whatsapp_7 --top whatsapp_8 \
      --out scripts/data/manifests/whatsapp_5_8_labels.jsonl
Consumed rows are included too: duplicates of audio already in the dataset (e.g. whatsapp_5/shorts
== whatsapp_4/3|4) are dropped later by build_clean_dataset.py's content check.

Example:
  python training/labels_db_to_jsonl.py --labels-db apps/labeling_app/data/labels_30_11_26-2.db \
      --source ../whatsapp_5 --source ../whatsapp_6 --source ../whatsapp_7 \
      --out data/manifests/whatsapp_5_6_7_labels.jsonl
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
