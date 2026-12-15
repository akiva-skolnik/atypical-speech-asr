"""CPU benchmark: NeMo PyTorch vs ONNX fp32 vs ONNX int8 on the pinned voice eval clips.

run  : transcribe every clip one at a time, record hyp + wall time  -> <out>/<name>.json
score: WER/CER vs reference and vs the GPU model's hyps (same norm as training) + speed

  python tools/bench_onnx_cpu.py run --engine nemo --nemo data/r4_best_ep11.nemo --clips DIR --out DIR
  python tools/bench_onnx_cpu.py run --engine onnx --onnx-dir onnx/r4 [--quant int8] [--threads 4] --clips DIR --out DIR
  python tools/bench_onnx_cpu.py score --clips DIR --out DIR

DIR/voice_eval.json: [{audio, source, ref, hyp (GPU greedy), wav}], wavs (16 kHz mono) in DIR/wav/.
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))


def load_clips(d):
    clips = json.load(open(Path(d) / "voice_eval.json", encoding="utf-8"))
    for c in clips:
        c["path"] = str(Path(d) / "wav" / c["wav"])
    return clips


def run(args):
    import soundfile as sf

    clips = load_clips(args.clips)
    if args.engine == "nemo":
        import torch
        import nemo.collections.asr as nemo_asr

        torch.set_num_threads(args.threads or os.cpu_count())
        t0 = time.time()
        model = nemo_asr.models.ASRModel.restore_from(args.nemo, map_location="cpu").eval()
        model.preprocessor.featurizer.dither = 0.0
        load_s = time.time() - t0

        def rec(path):
            with torch.inference_mode():
                h = model.transcribe([path], batch_size=1, verbose=False)[0]
            return h.text if hasattr(h, "text") else h
        name = "nemo_cpu"
    else:
        import onnx_asr
        import onnxruntime as ort

        so = ort.SessionOptions()
        if args.threads:
            so.intra_op_num_threads = args.threads
        t0 = time.time()
        model = onnx_asr.load_model("nemo-conformer-tdt", args.onnx_dir, quantization=args.quant,
                                    sess_options=so)
        load_s = time.time() - t0

        def rec(path):
            return model.recognize(path)
        name = f"onnx_{args.quant or 'fp32'}" + (f"_t{args.threads}" if args.threads else "")

    rec(clips[0]["path"])  # warm-up
    rows, total_audio, total_s = [], 0.0, 0.0
    for c in clips:
        dur = sf.info(c["path"]).duration
        t = time.time()
        hyp = rec(c["path"])
        dt = time.time() - t
        rows.append({"audio": c["audio"], "hyp": hyp, "sec": round(dt, 3), "dur": round(dur, 2)})
        total_audio += dur
        total_s += dt
    res = {"name": name, "load_s": round(load_s, 1), "audio_s": round(total_audio, 1),
           "compute_s": round(total_s, 1), "rtf": round(total_s / total_audio, 4), "rows": rows}
    out = Path(args.out) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: load {load_s:.1f}s, {total_s:.1f}s for {total_audio:.0f}s audio, RTF {res['rtf']}")


def score(args):
    import jiwer
    from hebrew_text_norm import norm

    clips = {c["audio"]: c for c in load_clips(args.clips)}

    def wc(refs, hyps):
        pairs = [(norm(r), norm(h)) for r, h in zip(refs, hyps)]
        pairs = [(r, h) for r, h in pairs if r]
        r, h = [p[0] for p in pairs], [p[1] for p in pairs]
        return jiwer.wer(r, h), jiwer.cer(r, h)

    refs = [c["ref"] for c in clips.values()]
    gpu = [c["hyp"] for c in clips.values()]
    w, c_ = wc(refs, gpu)
    print(f"{'engine':16} {'WER':>6} {'CER':>6} | {'vs GPU WER':>10} {'CER':>6} {'same':>5} | {'RTF':>6} {'load':>5} {'p95 s':>6}")
    print(f"{'gpu (r4 eval)':16} {w:6.3f} {c_:6.3f} |")
    for f in sorted(Path(args.out).glob("*.json")):
        res = json.loads(f.read_text(encoding="utf-8"))
        by = {r["audio"]: r for r in res["rows"]}
        hyps = [by[a]["hyp"] for a in clips]
        w, c_ = wc(refs, hyps)
        gw, gc = wc(gpu, hyps)
        same = sum(norm(a) == norm(b) for a, b in zip(gpu, hyps)) / len(hyps)
        secs = sorted(r["sec"] for r in res["rows"])
        p95 = secs[int(0.95 * (len(secs) - 1))]
        print(f"{res['name']:16} {w:6.3f} {c_:6.3f} | {gw:10.3f} {gc:6.3f} {same:5.0%} | {res['rtf']:6.3f} "
              f"{res['load_s']:5.1f} {p95:6.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", choices=["nemo", "onnx"], required=True)
    r.add_argument("--nemo")
    r.add_argument("--onnx-dir")
    r.add_argument("--quant", default=None)
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--clips", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--clips", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
