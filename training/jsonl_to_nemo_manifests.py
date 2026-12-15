#!/usr/bin/env python3
"""dataset.jsonl -> NeMo train/eval manifests in one step (replaces create_hf_asr_dataset.py +
export_hf_asr_to_nemo_manifests.py for NeMo training). Needs only the stdlib and ffmpeg.

Input rows: {"audio": "<top>/<rel>", "sentence": "...", "duration": sec}. Paths are relative to
--audio-root (default: the dataset's folder).

What it does:
  * optional label fixes (--label-fixes: jsonl with file/audio, old, new): applied here, the
    dataset itself is never edited;
  * text normalization (--text-norm full = norm() from hebrew_text_norm.py);
  * source filters (--include/--exclude-top-folder match the first path component) and
    duration filters (--min-sec/--max-sec, using the stored duration);
  * a STABLE split: a row goes to eval iff hash(seed, audio path) < --eval-ratio. Adding new
    clips never moves old ones between train and eval. --eval-list pins the eval set to a file
    of audio paths (e.g. a previous run's eval_audio.txt);
  * converts each clip once to 16 kHz mono PCM WAV under --audio-cache-dir/<top>/<rel>.wav and
    reuses it on later runs (put the cache on nvme; it is cheap to rebuild).

Outputs in --output-dir: train.jsonl, eval.jsonl (NeMo: audio_filepath, duration, text, plus
source and audio for per-source breakdowns), eval_audio.txt, summary.json.

Example:
  python training/jsonl_to_nemo_manifests.py --dataset /data/dataset/dataset.jsonl \
      --output-dir /opt/dlami/nvme/manifests/v7 --audio-cache-dir /opt/dlami/nvme/audio_16k \
      --eval-ratio 0.15 --min-sec 1 --max-sec 15 --exclude-top-folder media
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hebrew_text_norm import norm as full_norm  # noqa: E402

import re  # noqa: E402

_LIGHT_STRIP = re.compile(r"[֑-ׇ‎‏‪-‮]")


def light_norm(text: str) -> str:
    text = _LIGHT_STRIP.sub("", str(text)).replace("׳", "'").replace("״", '"')
    return re.sub(r"\s+", " ", text).strip()


NORMALIZERS = {"full": lambda t: light_norm(full_norm(t)), "light": light_norm, "none": lambda t: str(t).strip()}


def top_folder(audio: str) -> str:
    return audio.replace("\\", "/").lstrip("./").split("/")[0]


def in_eval(audio: str, seed: int, ratio: float) -> bool:
    digest = hashlib.sha1(f"{seed}:{audio}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF < ratio


def ffprobe_duration(path: Path) -> float | None:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return None


def to_16k_mono(source: Path, dest: Path) -> str | None:
    """Convert once; returns an error message or None."""
    if dest.is_file() and dest.stat().st_size:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp.wav")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)],
        capture_output=True, text=True,
    )
    if result.returncode:
        tmp.unlink(missing_ok=True)
        return result.stderr.strip()[-300:]
    tmp.replace(dest)
    return None


def load_label_fixes(path: Path) -> dict[str, dict]:
    fixes = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "proposed":  # awaiting human review: never applied
                    continue
                key = (row.get("file") or row.get("audio") or "").replace("\\", "/")
                fixes[key] = row
    return fixes


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--audio-root", help="Default: the dataset's folder")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--audio-cache-dir", required=True, help="16 kHz mono WAV cache (reused across runs)")
    p.add_argument("--eval-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-list", help="File with one audio path per line; pins the eval set")
    p.add_argument("--min-sec", type=float, default=0.0)
    p.add_argument("--max-sec", type=float, default=0.0, help="0 = no limit")
    p.add_argument("--include-top-folder", action="append", default=[])
    p.add_argument("--exclude-top-folder", action="append", default=[])
    p.add_argument("--text-norm", choices=sorted(NORMALIZERS), default="full")
    p.add_argument("--label-fixes", help="jsonl of {file, old, new, ...}; rows with empty new are dropped")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()
    dataset = Path(args.dataset)
    root = Path(args.audio_root) if args.audio_root else dataset.parent
    out_dir = Path(args.output_dir)
    cache = Path(args.audio_cache_dir)
    normalize = NORMALIZERS[args.text_norm]
    fixes = load_label_fixes(Path(args.label_fixes)) if args.label_fixes else {}
    eval_pinned = None
    if args.eval_list:
        eval_pinned = {l.strip() for l in Path(args.eval_list).read_text(encoding="utf-8").splitlines() if l.strip()}

    skipped = Counter()
    fix_stats = Counter()
    rows = []
    with dataset.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            audio = (row.get("audio") or row.get("file") or "").replace("\\", "/")
            text = row.get("sentence") or row.get("text") or row.get("transcript") or ""
            top = top_folder(audio)
            if top in args.exclude_top_folder or (args.include_top_folder and top not in args.include_top_folder):
                skipped["top_folder_filter"] += 1
                continue
            fix = fixes.get(audio)
            if fix is not None:
                old = fix.get("old")
                if old is not None and old != text:
                    fix_stats["stale_old_text"] += 1  # dataset changed since the fix was written; still applied
                text = fix.get("new") or ""
                fix_stats["applied"] += 1
                if not text.strip():
                    skipped["dropped_by_label_fix"] += 1
                    continue
            if "???" in text:
                skipped["unsure_text_???"] += 1
                continue
            text = normalize(text)
            if not text:
                skipped["empty_text"] += 1
                continue
            source = root / audio
            if not source.is_file():
                skipped["missing_audio"] += 1
                print(f"missing audio: {source}")
                continue
            sec = row.get("duration")
            if sec is None:
                sec = ffprobe_duration(source)
            if sec is None:
                skipped["unreadable_audio"] += 1
                continue
            if sec < args.min_sec or (args.max_sec > 0 and sec > args.max_sec):
                skipped["duration_filter"] += 1
                continue
            rows.append({"audio": audio, "text": text, "duration": float(sec), "source": top, "src_path": source})
    unknown_fixes = set(fixes) - {r["audio"] for r in rows}
    if fixes:
        fix_stats["not_matching_kept_rows"] = len(unknown_fixes)

    def convert(r):
        dest = cache / (r["audio"].rsplit(".", 1)[0] + ".wav")
        return r, dest, to_16k_mono(r["src_path"], dest)

    manifests = defaultdict(list)
    with ThreadPoolExecutor(args.workers) as pool:
        for r, dest, error in pool.map(convert, rows):
            if error:
                skipped["ffmpeg_failed"] += 1
                print(f"ffmpeg failed for {r['audio']}: {error}")
                continue
            split = "eval" if (r["audio"] in eval_pinned if eval_pinned is not None
                               else in_eval(r["audio"], args.seed, args.eval_ratio)) else "train"
            manifests[split].append({
                "audio_filepath": str(dest.resolve()),
                "duration": round(r["duration"], 3),
                "text": r["text"],
                "source": r["source"],
                "audio": r["audio"],
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"args": {k: v for k, v in vars(args).items()}, "skipped": dict(skipped), "label_fixes": dict(fix_stats)}
    for split in ("train", "eval"):
        items = manifests.get(split, [])
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        per_source = defaultdict(lambda: [0, 0.0])
        for item in items:
            per_source[item["source"]][0] += 1
            per_source[item["source"]][1] += item["duration"]
        summary[split] = {
            "rows": len(items),
            "hours": round(sum(i["duration"] for i in items) / 3600, 3),
            "per_source": {k: {"rows": n, "minutes": round(s / 60, 1)} for k, (n, s) in sorted(per_source.items())},
        }
    (out_dir / "eval_audio.txt").write_text(
        "\n".join(sorted(i["audio"] for i in manifests.get("eval", []))) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("skipped", "label_fixes")}, ensure_ascii=False))
    for split in ("train", "eval"):
        print(split, summary[split]["rows"], "rows,", summary[split]["hours"], "h")


if __name__ == "__main__":
    main()
