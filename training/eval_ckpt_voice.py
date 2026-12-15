"""Score a weights-only .ckpt on a manifest (voice WER/CER, Hebrew norm), with an explicit base .nemo for architecture+tokenizer.
usage: eval_ckpt_voice.py <base.nemo|hf-name> <ckpt> <manifest.jsonl> [device]"""
import sys, os, json, torch, jiwer
sys.path.insert(0, os.path.dirname(__file__))
from hebrew_text_norm import norm
import nemo.collections.asr as nemo_asr
base, ck, man = sys.argv[1:4]; dev = sys.argv[4] if len(sys.argv) > 4 else 'cpu'
m = nemo_asr.models.ASRModel.restore_from(base, map_location='cpu') if base.endswith('.nemo') else nemo_asr.models.ASRModel.from_pretrained(base, map_location='cpu')
miss = m.load_state_dict(torch.load(ck, map_location='cpu', weights_only=False)['state_dict'], strict=False)
print('missing/unexpected', len(miss.missing_keys), len(miss.unexpected_keys))
m = m.eval().to(dev)
rows = [json.loads(l) for l in open(man)]
with torch.inference_mode():
    hy = m.transcribe([r['audio_filepath'] for r in rows], batch_size=4, verbose=False)
hy = [h.text if hasattr(h, 'text') else h for h in hy]
ref = [norm(r['text']) for r in rows]; hyp = [norm(h) for h in hy]
print(f"{os.path.basename(ck)}: n={len(rows)} WER {jiwer.wer(ref, hyp):.3f} CER {jiwer.cer(ref, hyp):.3f}")
