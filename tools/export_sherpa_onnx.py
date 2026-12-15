#!/usr/bin/env python3
"""Export a fine-tuned Parakeet TDT .nemo to the sherpa-onnx layout (offline NeMo transducer), for the Android app.

Writes to --out:
  encoder.onnx (+ .data), decoder.onnx, joiner.onnx   fp32 (NeMo per-module export)
  encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx   dynamic int8, MatMul only, per-channel
                                                           (quantizing the Conv layers too cost 3.5 WER points)
  tokens.txt

Follows sherpa-onnx's scripts/nemo/parakeet-tdt-0.6b-v2/export_onnx.py: separate encoder/decoder/joiner and the
encoder metadata sherpa-onnx reads (vocab_size, normalize_type, pred_rnn_layers, pred_hidden, subsampling_factor,
feat_dim, model_type). TDT is detected from the joiner's extra duration outputs.

  python tools/export_sherpa_onnx.py --nemo data/soup_r12r4_0.5.nemo --out onnx_sherpa/soup05
  python tools/export_sherpa_onnx.py --check --out onnx_sherpa/soup05 --clips <dir with voice_eval.json> [--int8]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def export(nemo, out):
    import onnx
    import torch
    import nemo.collections.asr as nemo_asr

    m = nemo_asr.models.ASRModel.restore_from(nemo, map_location="cpu").eval()
    m.preprocessor.featurizer.dither = 0.0
    m.preprocessor.featurizer.pad_to = 0
    vocab = list(m.joint.vocabulary)
    with open(out / "tokens.txt", "w", encoding="utf-8") as f:
        for i, s in enumerate(vocab):
            f.write(f"{s} {i}\n")
        f.write(f"<blk> {len(vocab)}\n")
    with torch.inference_mode():
        m.encoder.export(str(out / "encoder.onnx"))
        m.decoder.export(str(out / "decoder.onnx"))
        m.joint.export(str(out / "joiner.onnx"))

    norm = m.cfg.preprocessor.normalize
    meta = {
        "vocab_size": m.decoder.vocab_size,
        "normalize_type": "" if norm == "NA" else norm,
        "pred_rnn_layers": m.decoder.pred_rnn_layers,
        "pred_hidden": m.decoder.pred_hidden,
        "subsampling_factor": int(m.cfg.encoder.subsampling_factor),
        "model_type": "EncDecRNNTBPEModel",
        "version": "2",
        "model_author": "NeMo",
        "comment": "personal fine-tune; only the transducer branch is exported",
        "feat_dim": int(m.cfg.preprocessor.features),
        "url": "personal-parakeet-tdt",  # older sherpa-onnx detects TDT only by "tdt" in the url
        "is_tdt": 1,  # sherpa-onnx otherwise treats it as plain RNNT (joiner output = vocab + blank + durations)
    }
    enc = onnx.load(str(out / "encoder.onnx"))
    while enc.metadata_props:
        enc.metadata_props.pop()
    for k, v in meta.items():
        p = enc.metadata_props.add()
        p.key, p.value = k, str(v)
    for f in os.listdir(out):  # torch leaves one external-data file per tensor; fold them into one
        if f not in {"encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"}:
            os.remove(out / f)
    onnx.save_model(enc, str(out / "encoder.onnx"), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="encoder.onnx.data", size_threshold=1024)
    print("exported", meta)


def quantize(out):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name in ("encoder", "decoder", "joiner"):
        dst = out / f"{name}.int8.onnx"
        quantize_dynamic(str(out / f"{name}.onnx"), str(dst), weight_type=QuantType.QUInt8, per_channel=True,
                         op_types_to_quantize=["MatMul"], use_external_data_format=False)
        print(f"{dst.name}: {dst.stat().st_size / 1e6:.0f} MB")


def check(out, clips, int8, threads, limit):
    """Transcribe the voice eval clips with sherpa-onnx (as the phone will) and score with the training norm."""
    import jiwer
    import sherpa_onnx
    import soundfile as sf

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    from hebrew_text_norm import norm

    s = ".int8" if int8 else ""
    t0 = time.time()
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(out / f"encoder{s}.onnx"), decoder=str(out / f"decoder{s}.onnx"),
        joiner=str(out / f"joiner{s}.onnx"), tokens=str(out / "tokens.txt"),
        model_type="nemo_transducer", num_threads=threads, decoding_method="greedy_search", feature_dim=128)
    load = time.time() - t0
    rows = json.load(open(Path(clips) / "voice_eval.json", encoding="utf-8"))[: limit or None]
    refs, hyps, secs, audio = [], [], [], 0.0
    for r in rows:
        x, sr = sf.read(str(Path(clips) / "wav" / r["wav"]), dtype="float32")
        st = rec.create_stream()
        st.accept_waveform(sr, x)
        t = time.time()
        rec.decode_stream(st)
        secs.append(time.time() - t)
        audio += len(x) / sr
        refs.append(norm(r["ref"]))
        hyps.append(norm(st.result.text))
    pairs = [(a, b) for a, b in zip(refs, hyps) if a]
    w = jiwer.wer([a for a, _ in pairs], [b for _, b in pairs])
    c = jiwer.cer([a for a, _ in pairs], [b for _, b in pairs])
    gpu = [norm(r["hyp"]) for r in rows]
    same = sum(a == b for a, b in zip(gpu, hyps)) / len(hyps)
    print(f"sherpa{s} threads={threads}: WER {w:.3f} CER {c:.3f}, same text as GPU {same:.0%}, load {load:.1f}s, "
          f"RTF {sum(secs) / audio:.3f}, p95 {sorted(secs)[int(0.95 * (len(secs) - 1))]:.2f}s  (n={len(pairs)})")
    print("example:", hyps[0], "| ref:", refs[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nemo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--skip-export", action="store_true", help="only quantize existing fp32 files")
    ap.add_argument("--clips")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.check:
        check(out, a.clips, a.int8, a.threads, a.limit)
    else:
        if not a.skip_export:
            export(a.nemo, out)
        quantize(out)  # run with --skip-export in a fresh process if RAM is tight (~7 GB peak for the encoder)


if __name__ == "__main__":
    main()
