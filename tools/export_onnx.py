"""Export a fine-tuned Parakeet TDT .nemo to ONNX (fp32 + dynamic int8) in the layout onnx-asr loads.

Writes to --out:
  encoder-model.onnx (+ .data), decoder_joint-model.onnx       fp32, from NeMo's exporter
  encoder-model.int8.onnx, decoder_joint-model.int8.onnx       dynamic int8 weights (onnxruntime)
  vocab.txt, config.json

usage (CPU is fine; needs ~6 GB RAM):
  python tools/export_onnx.py --nemo data/r4_best_ep11.nemo --out onnx/r4
then:
  import onnx_asr; m = onnx_asr.load_model("nemo-conformer-tdt", "onnx/r4", quantization="int8")
  m.recognize("clip.wav")
"""
import argparse, json, os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-export", action="store_true", help="only (re)quantize existing fp32 files")
    ap.add_argument("--per-tensor", dest="per_channel", action="store_false",
                    help="per-tensor scales (default per-channel: on r4 per-tensor cost +1.5 pt CER; signed QInt8 per-channel broke the model, WER 1.0)")
    ap.add_argument("--ops", default="MatMul", help="op types to quantize (default MatMul: quantizing Conv too cost r12 +3.5 pt WER; empty = all supported)")
    ap.add_argument("--suffix", default="int8", help="output name: <model>.<suffix>.onnx")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_export:
        import torch
        import nemo.collections.asr as nemo_asr

        model = nemo_asr.models.ASRModel.restore_from(args.nemo, map_location="cpu")
        model.eval()
        # Deterministic features, no padding to a multiple of 16 frames (onnx-asr computes features itself).
        model.preprocessor.featurizer.dither = 0.0
        model.preprocessor.featurizer.pad_to = 0
        with torch.inference_mode():
            model.export(str(out / "model.onnx"))  # TDT -> encoder-model.onnx + decoder_joint-model.onnx
        with open(out / "vocab.txt", "w", encoding="utf-8") as f:
            for i, tok in enumerate([*model.tokenizer.vocab, "<blk>"]):
                f.write(f"{tok} {i}\n")
        pre = model.cfg.preprocessor
        cfg = {
            "model_type": "nemo-conformer-tdt",
            "features_size": int(pre.features),
            "subsampling_factor": int(model.cfg.encoder.subsampling_factor),
        }
        (out / "config.json").write_text(json.dumps(cfg))
        # NeMo/torch export leaves one external-data file per tensor: fold them into encoder-model.onnx.data
        import onnx
        enc = onnx.load(str(out / "encoder-model.onnx"))  # loads external data from the folder
        keep = {"encoder-model.onnx", "decoder_joint-model.onnx", "vocab.txt", "config.json"}
        for f in os.listdir(out):
            if f not in keep and not f.endswith(".int8.onnx"):
                os.remove(out / f)
        onnx.save_model(enc, str(out / "encoder-model.onnx"), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="encoder-model.onnx.data", size_threshold=1024)
        del enc
        print("exported:", sorted(os.listdir(out)), cfg)

    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name in ("encoder-model", "decoder_joint-model"):
        src, dst = out / f"{name}.onnx", out / f"{name}.{args.suffix}.onnx"
        kw = dict(op_types_to_quantize=args.ops.split(",")) if args.ops else {}
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8,
                         per_channel=args.per_channel, use_external_data_format=False, **kw)
        print(f"{dst.name}: {dst.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
