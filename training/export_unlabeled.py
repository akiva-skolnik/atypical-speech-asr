#!/usr/bin/env python3
"""Find audio that is not labeled yet and export it (copy + list), instead of keeping an unlabeled/ folder.

A file counts as labeled when any of these hold:
  * its "<top>/<rel>" path is in the dataset jsonl (top = the source dir's folder name),
  * its audio content (MD5) equals a dataset file (catches copies under other names/folders),
  * it has a row in a labeling-app export / labels DB (incl. "not her" and "skip" rows) given via
    --labels-jsonl / --labels-db. Those paths may lack the top folder; then they match on <rel>.

Example:
  python training/export_unlabeled.py --dataset ../dataset/dataset.jsonl \
      --source ../whatsapp_5 --source ../whatsapp_6 --source ../whatsapp_7 \
      --labels-db apps/labeling_app/data/labels_30_11_26.db --out ../unlabeled
"""

import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

AUDIO_EXTS = {".opus", ".ogg", ".wav", ".mp3", ".m4a", ".amr", ".flac", ".aac"}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(p: str) -> str:
    return p.replace("\\", "/").lstrip("./").casefold()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="dataset.jsonl; audio paths relative to its folder")
    p.add_argument("--dataset-root", help="Folder the dataset paths are relative to (default: its folder)")
    p.add_argument("--source", action="append", required=True, help="Audio dir to scan; its name is the top folder")
    p.add_argument("--labels-jsonl", action="append", default=[], help="Labeling-app export(s) to treat as labeled")
    p.add_argument("--labels-db", action="append", default=[], help="Labeling-app sqlite DB(s) to treat as labeled")
    p.add_argument("--no-hash", action="store_true", help="Skip content matching against the dataset (faster)")
    p.add_argument("--out", help="Copy unlabeled files to <out>/<top>/<rel> and write <out>/unlabeled.jsonl")
    return p.parse_args()


def main():
    args = parse_args()
    dataset = Path(args.dataset)
    root = Path(args.dataset_root) if args.dataset_root else dataset.parent

    labeled_paths: set[str] = set()
    labeled_hashes: set[str] = set()
    with dataset.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            audio = json.loads(line).get("audio") or ""
            labeled_paths.add(norm(audio))
            if not args.no_hash and (root / audio).is_file():
                labeled_hashes.add(md5(root / audio))

    app_paths: set[str] = set()  # may or may not include the top folder
    for path in args.labels_jsonl:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    app_paths.add(norm(row.get("file") or row.get("audio") or ""))
    for path in args.labels_db:
        conn = sqlite3.connect(path)
        app_paths.update(norm(r[0]) for r in conn.execute("SELECT file FROM labels"))
        conn.close()

    unlabeled = []
    reasons = {"dataset_path": 0, "dataset_audio": 0, "labels_app": 0}
    for src in map(Path, args.source):
        top = src.name
        for f in sorted(src.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in AUDIO_EXTS:
                continue
            rel = norm(str(f.relative_to(src)))
            full = f"{top.casefold()}/{rel}"
            if full in labeled_paths:
                reasons["dataset_path"] += 1
            elif full in app_paths or rel in app_paths:
                reasons["labels_app"] += 1
            elif not args.no_hash and md5(f) in labeled_hashes:
                reasons["dataset_audio"] += 1
            else:
                unlabeled.append((top, str(f.relative_to(src)).replace("\\", "/"), f))

    print(f"labeled/skipped: {reasons}; unlabeled: {len(unlabeled)}")
    if not args.out:
        for top, rel, _ in unlabeled:
            print(f"{top}/{rel}")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen_hashes = set()
    written = 0
    with (out / "unlabeled.jsonl").open("w", encoding="utf-8") as listing:
        for top, rel, f in unlabeled:
            digest = md5(f)
            if digest in seen_hashes:  # identical copy in two sources (e.g. whatsapp_6 and whatsapp_7)
                continue
            seen_hashes.add(digest)
            dest = out / top / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            listing.write(json.dumps({"audio": f"{top}/{rel}", "source": str(f)}, ensure_ascii=False) + "\n")
            written += 1
    print(f"copied {written} files to {out}")


if __name__ == "__main__":
    main()
