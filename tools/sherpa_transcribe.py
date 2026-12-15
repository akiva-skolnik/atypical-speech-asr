"""Transcribe <dir>/<name>.wav for each <name>.opus listed in <dir>/list.txt with a sherpa-onnx export; writes
<dir>/out.json {name: text} and <dir>/conf.json {name: mean token log-probability} (higher = surer). Runs in the WSL env that has sherpa-onnx (see tools/phone_sync.py).

    python tools/sherpa_transcribe.py <model dir> <dir>
"""
import json
import sys

import sherpa_onnx
import soundfile as sf

m, d = sys.argv[1], sys.argv[2]
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=f"{m}/encoder.int8.onnx", decoder=f"{m}/decoder.int8.onnx", joiner=f"{m}/joiner.int8.onnx",
    tokens=f"{m}/tokens.txt", model_type="nemo_transducer", num_threads=8, decoding_method="greedy_search",
    feature_dim=128)
out = {}
conf = {}
for f in open(f"{d}/list.txt").read().split():
    x, sr = sf.read(f"{d}/{f.rsplit('.', 1)[0]}.wav", dtype="float32")
    st = rec.create_stream()
    st.accept_waveform(sr, x)
    rec.decode_stream(st)
    out[f] = st.result.text
    lp = list(st.result.ys_log_probs)
    conf[f] = sum(lp) / len(lp) if lp else None
json.dump(out, open(f"{d}/out.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(conf, open(f"{d}/conf.json", "w"))
print(len(out), "transcribed")
