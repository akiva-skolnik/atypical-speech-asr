"""Voice-subset (whatsapp* + shorts) WER/CER from an eval_nemo.py output json. usage: voice_score.py <eval.json> [...]"""
import json, sys, jiwer
for f in sys.argv[1:]:
    rows = [r for r in json.load(open(f))['rows'] if r['ref'] and (r['source'] or '').startswith(('whatsapp', 'shorts'))]
    ref, hyp = [r['ref'] for r in rows], [r['hyp'] for r in rows]
    print(f"{f}: voice n={len(rows)} WER {jiwer.wer(ref, hyp):.3f} CER {jiwer.cer(ref, hyp):.3f}")
