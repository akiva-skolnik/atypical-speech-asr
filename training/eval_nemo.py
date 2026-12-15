"""Eval a NeMo ASR model on a manifest: WER/CER overall + per source (shared Hebrew norm). Usage: eval_nemo.py <model.nemo|hf-name> <eval.jsonl> <out.json>"""
import sys, json, collections, os
sys.path.insert(0, os.path.dirname(__file__))
import jiwer
from hebrew_text_norm import norm
import nemo.collections.asr as nemo_asr, torch
m, man, out = sys.argv[1:4]
BASE = 'thewh1teagle/parakeet-tdt-0.6b-v3-he'
if m.endswith('.nemo'): model = nemo_asr.models.ASRModel.restore_from(m)
elif m.endswith('.ckpt'):
    model = nemo_asr.models.ASRModel.from_pretrained(BASE)
    model.load_state_dict(torch.load(m, map_location='cpu', weights_only=False)['state_dict'], strict=False)
    if len(sys.argv) > 4: model.save_to(sys.argv[4])  # optional: export .nemo
else: model = nemo_asr.models.ASRModel.from_pretrained(m)
model = model.eval().to('cuda' if torch.cuda.is_available() else 'cpu')
if os.environ.get('BEAM'):  # e.g. BEAM=4 -> TDT beam search instead of greedy
    from omegaconf import open_dict
    dc = model.cfg.decoding
    with open_dict(dc):
        dc.strategy = os.environ.get('STRAT', 'beam'); dc.beam.beam_size = int(os.environ['BEAM']); dc.beam.return_best_hypothesis = True
    model.change_decoding_strategy(dc)
rows = [json.loads(l) for l in open(man)]
hyp = model.transcribe([r['audio_filepath'] for r in rows], batch_size=8)
hyp = [h.text if hasattr(h, 'text') else h for h in hyp]
res = []
for r, h in zip(rows, hyp):
    res.append(dict(audio=r.get('audio'), source=r.get('source'), ref=norm(r['text']), hyp=norm(h)))
def sc(rs):
    rs = [x for x in rs if x['ref']]
    return dict(n=len(rs), wer=round(jiwer.wer([x['ref'] for x in rs], [x['hyp'] for x in rs]), 4),
                cer=round(jiwer.cer([x['ref'] for x in rs], [x['hyp'] for x in rs]), 4))
summ = {'all': sc(res)}
by = collections.defaultdict(list)
for x in res: by[x['source']].append(x)
for k, v in sorted(by.items(), key=lambda kv: str(kv[0])): summ[str(k)] = sc(v)
json.dump(dict(summary=summ, rows=res), open(out, 'w'), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False))
