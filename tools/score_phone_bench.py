#!/usr/bin/env python3
"""Score the Android app's benchmark (files/bench/result.json) with the training normalization.

  adb pull /sdcard/Android/data/<APP_ID>/files/bench/result.json phone_result.json
  python tools/score_phone_bench.py phone_result.json [--clips data/voice_eval_clips]

Prints WER/CER vs the labels and agreement with the GPU model's text, plus speed.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import jiwer  # noqa: E402
from hebrew_text_norm import norm  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("--clips", default=str(Path(__file__).resolve().parents[1] / "data" / "voice_eval_clips"))
    a = p.parse_args()
    res = json.load(open(a.result, encoding="utf-8"))
    clips = {c["audio"]: c for c in json.load(open(Path(a.clips) / "voice_eval.json", encoding="utf-8"))}
    rows = [r for r in res["rows"] if r["audio"] in clips and norm(clips[r["audio"]]["ref"])]
    ref = [norm(clips[r["audio"]]["ref"]) for r in rows]
    hyp = [norm(r["hyp"]) for r in rows]
    gpu = [norm(clips[r["audio"]]["hyp"]) for r in rows]
    ms = sorted(r["ms"] for r in rows)
    print(f"{res['engine']}: n={len(rows)}  WER {jiwer.wer(ref, hyp):.3f}  CER {jiwer.cer(ref, hyp):.3f}  "
          f"(GPU model on same clips: WER {jiwer.wer(ref, gpu):.3f})  same text as GPU {sum(a == b for a, b in zip(gpu, hyp)) / len(rows):.0%}")
    print(f"speed: RTF {res['rtf']:.3f}  median {ms[len(ms) // 2]} ms  p95 {ms[int(0.95 * (len(ms) - 1))]} ms  "
          f"load {res['load_ms']} ms")
    for r in rows:  # latency for short utterances (keyboard use)
        r["dur"] = float(r["dur"])
    short = sorted(r["ms"] for r in rows if r["dur"] <= 6)
    if short:
        print(f"clips <= 6 s (n={len(short)}): median {short[len(short) // 2]} ms, max {short[-1]} ms")


if __name__ == "__main__":
    main()
