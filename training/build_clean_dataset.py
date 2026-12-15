#!/usr/bin/env python3
"""Build a clean, self-contained training folder: dataset.jsonl + audio, preferring original audio.

Layout written to --output (this is what you upload to S3 and pass as --audio-root):

    <output>/dataset.jsonl        {"audio": "<top>/<rel path>", "sentence": "...", "duration": sec}
    <output>/<top>/<rel path>     the audio files (copied, never the 192 kHz re-conversions)
    <output>/build_report.json    counts, dropped rows, duplicates

Each top folder is mapped to the directory holding its ORIGINAL audio (see --map). Rows can also
come from extra label files (--extra-jsonl) whose paths are already "<top>/<rel>" and whose audio
lives under --extra-audio-root/<top>/<rel>.

Duplicates are detected by audio content (MD5), because the same recording often exists under
several names/folders. The first occurrence wins; --prefer-top lists folders that win ties
(e.g. whatsapp_4 over the re-converted shorts copies).
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def duration(path: Path) -> float | None:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return None


def fix_suffix(audio: str, src: Path) -> str:
    """Make the dataset path's extension match the real file (rows sometimes say .opus for a .wav)."""
    stem, dot, ext = audio.rpartition(".")
    if dot and ext.lower() != src.suffix.lower().lstrip("."):
        return f"{stem}{src.suffix.lower()}"
    return audio


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


AUDIO_EXTS = {".opus", ".ogg", ".wav", ".mp3", ".m4a", ".amr", ".flac", ".aac"}


def add_unlabeled(args, out: Path, dataset_paths: set[str], dataset_hashes: set[str]) -> dict:
    """Copy not-yet-labeled clips next to the labeled ones (no dataset row), minus 'not her' clips."""
    import sqlite3

    not_her: set[str] = set()  # app paths are relative to the source root, sometimes with the top folder
    for db in args.labels_db:
        conn = sqlite3.connect(db)
        not_her.update(r[0].replace("\\", "/").casefold() for r in conn.execute("SELECT file FROM labels WHERE not_her = 1"))
        conn.close()
    stats = Counter()
    copied = []
    seen = set(dataset_hashes)
    for src_dir in map(Path, args.unlabeled_source):
        top = src_dir.name
        for f in sorted(src_dir.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in AUDIO_EXTS:
                continue
            rel = str(f.relative_to(src_dir)).replace("\\", "/")
            audio = f"{top}/{rel}"
            if audio in dataset_paths:
                stats["in_dataset"] += 1
                continue
            if rel.casefold() in not_her or audio.casefold() in not_her:
                stats["not_her"] += 1
                continue
            digest = md5(f)
            if digest in seen:
                stats["duplicate_audio"] += 1  # copy of a dataset clip or of another unlabeled clip
                continue
            seen.add(digest)
            dest = out / audio
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.stat().st_size != f.stat().st_size:
                shutil.copy2(f, dest)
            copied.append(audio)
    # Prune files left from earlier builds (e.g. a clip since marked "not her"). Only inside the
    # --unlabeled-source top folders, and only audio that is neither a dataset row nor copied now.
    keep = dataset_paths | set(copied)
    removed = []
    for src_dir in map(Path, args.unlabeled_source):
        top_out = out / src_dir.name
        if not top_out.is_dir():
            continue
        for f in sorted(top_out.rglob("*")):
            if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                audio = f"{src_dir.name}/{str(f.relative_to(top_out)).replace(chr(92), '/')}"
                if audio not in keep:
                    f.unlink()
                    removed.append(audio)
    result = dict(stats)
    result["removed_stale"] = removed
    result["copied_count"] = len(copied)
    result["copied"] = copied
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="Existing dataset.jsonl (audio = <top>/<rel>)")
    p.add_argument("--output", required=True)
    p.add_argument(
        "--map",
        action="append",
        default=[],
        metavar="TOP=DIR",
        help="Top folder -> directory with its original audio (repeatable). Rows whose top folder is "
        "not mapped are looked up in --default-root/<top>.",
    )
    p.add_argument("--default-root", help="Fallback root holding <top>/<rel> (e.g. ml_data/audio)")
    p.add_argument("--extra-jsonl", action="append", default=[], help="More rows, paths already <top>/<rel>")
    p.add_argument("--extra-audio-root", help="Root holding <top>/<rel> for --extra-jsonl rows")
    p.add_argument("--prefer-top", action="append", default=[], help="Top folders that win duplicate ties")
    p.add_argument(
        "--original-search",
        action="append",
        default=[],
        help="Dirs searched (recursively, by file stem) for the original recording of a .wav row. "
        "Used only when its duration matches the wav within --duration-tolerance, so trimmed cuts "
        "are never replaced by the full recording.",
    )
    p.add_argument("--duration-tolerance", type=float, default=0.1)
    p.add_argument("--drop-top", action="append", default=[], help="Top folders to drop (known duplicates of another folder)")
    p.add_argument(
        "--unlabeled-source",
        action="append",
        default=[],
        help="Source dir (its name = top folder, e.g. whatsapp_5) whose files NOT in the dataset are also "
        "copied to <output>/<top>/<rel>, without a dataset.jsonl row (export_unlabeled.py finds them). "
        "Skips copies of dataset audio and clips marked 'not her' in --labels-db.",
    )
    p.add_argument("--labels-db", action="append", default=[], help="Labeling-app DB(s): not_her rows are excluded")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output)
    mapping = {}
    for item in args.map:
        top, _, directory = item.partition("=")
        mapping[top] = Path(directory)
    default_root = Path(args.default_root) if args.default_root else None
    extra_root = Path(args.extra_audio_root) if args.extra_audio_root else None

    candidates = []  # (audio, sentence, source_path)
    report = {"missing": [], "unmapped": [], "duplicates": [], "conflicting_text": []}
    counts = Counter()

    def resolve(audio: str, base: Path | None):
        rel = Path(audio)
        top, rest = rel.parts[0], Path(*rel.parts[1:])
        root = mapping.get(top)
        candidates_paths = []
        if root is not None:
            candidates_paths.append(root / rest)
        if base is not None:
            candidates_paths.append(base / rel)
        for cand in candidates_paths:
            for variant in (cand, cand.with_suffix(".opus"), cand.with_suffix(".wav")):
                if variant.is_file():
                    return variant
        return None

    for row in read_jsonl(Path(args.dataset)):
        audio = (row.get("audio") or row.get("file") or "").replace("\\", "/")
        text = row.get("sentence") or row.get("text") or row.get("transcript") or ""
        if audio.split("/")[0] in args.drop_top:
            report["dropped_top_folder"] = report.get("dropped_top_folder", 0) + 1
            continue
        src = resolve(audio, default_root)
        if src is None:
            report["missing"].append(audio)
            continue
        candidates.append((fix_suffix(audio, src), text, src))
    for extra in args.extra_jsonl:
        for row in read_jsonl(Path(extra)):
            audio = (row.get("audio") or row.get("file") or "").replace("\\", "/")
            text = row.get("sentence") or row.get("text") or ""
            src = resolve(audio, extra_root)
            if src is None:
                report["missing"].append(audio)
                continue
            candidates.append((fix_suffix(audio, src), text, src))

    if args.original_search:
        originals = defaultdict(list)
        for d in args.original_search:
            for f in Path(d).rglob("*"):
                if f.is_file() and f.suffix.lower() != ".wav":
                    originals[f.stem].append(f)
        replaced = []
        for i, (audio, text, src) in enumerate(candidates):
            if src.suffix.lower() != ".wav" or src.stem not in originals:
                continue
            d_wav = duration(src)
            for orig in originals[src.stem]:
                d_orig = duration(orig)
                if d_wav is not None and d_orig is not None and abs(d_wav - d_orig) <= args.duration_tolerance:
                    new_audio = str(Path(audio).with_suffix(orig.suffix.lower())).replace("\\", "/")
                    candidates[i] = (new_audio, text, orig)
                    replaced.append({"audio": new_audio, "from": str(src), "original": str(orig)})
                    break
            else:
                report.setdefault("original_duration_mismatch", []).append(
                    {"audio": audio, "wav_sec": d_wav, "originals": [str(o) for o in originals[src.stem]]}
                )
        report["replaced_with_original"] = replaced
        counts["replaced_with_original"] = len(replaced)
        print(f"replaced {len(replaced)} wav rows with their original recording")

    prefer = {t: i for i, t in enumerate(args.prefer_top)}
    candidates.sort(key=lambda c: prefer.get(c[0].split("/")[0], len(prefer)))  # stable
    seen_hash: dict[str, tuple[str, str]] = {}
    seen_path: set[str] = set()
    kept = []
    for audio, text, src in candidates:
        if audio in seen_path:
            report["duplicates"].append({"audio": audio, "kept": audio, "reason": "same path"})
            continue
        digest = md5(src)
        if digest in seen_hash:
            kept_audio, kept_text = seen_hash[digest]
            report["duplicates"].append({"audio": audio, "kept": kept_audio, "reason": "same audio content"})
            if kept_text != text:
                report["conflicting_text"].append({"audio": audio, "text": text, "kept": kept_audio, "kept_text": kept_text})
            continue
        seen_hash[digest] = (audio, text)
        seen_path.add(audio)
        kept.append((audio, text, src))

    counts.clear()
    for audio, _, src in kept:
        counts[audio.split("/")[0]] += 1
    report["kept_per_top_folder"] = dict(counts)
    report["kept"] = len(kept)
    report["input_rows"] = len(candidates) + len(report["missing"])
    report["source_formats"] = dict(Counter(src.suffix.lower() for _, _, src in kept))

    print(f"kept {len(kept)} rows from {report['input_rows']}; missing {len(report['missing'])}; "
          f"duplicates dropped {len(report['duplicates'])} ({len(report['conflicting_text'])} with different text)")
    print("per top folder:", dict(counts))
    if args.dry_run:
        print("dry run: nothing written")
        print(json.dumps({k: v[:5] if isinstance(v, list) else v for k, v in report.items()}, ensure_ascii=False, indent=1))
        return

    out.mkdir(parents=True, exist_ok=True)
    with (out / "dataset.jsonl").open("w", encoding="utf-8") as f:
        for audio, text, src in kept:
            dest = out / audio
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dest)
            sec = duration(src)
            row = {"audio": audio, "sentence": text, "duration": round(sec, 3) if sec is not None else None}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.unlabeled_source:
        report["unlabeled"] = add_unlabeled(args, out, {a for a, _, _ in kept}, set(seen_hash))
        print("unlabeled:", {k: v for k, v in report["unlabeled"].items() if k != "copied"})
    with (out / "build_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"wrote {out / 'dataset.jsonl'}")


if __name__ == "__main__":
    main()
