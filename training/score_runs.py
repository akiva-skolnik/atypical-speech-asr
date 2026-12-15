"""The main results table, one line per model, from eval_nemo.py jsons.
usage: score_runs.py <train_ref.jsonl> <name>=<eval.json>[,<long_eval.json>] ...
Groups: voice (whatsapp*/shorts), phone (the pinned eval_phone.txt split), long (long_eval > 15 s),
pool = voice+phone+long; novel/rep = pool clips whose normalized ref does (not) occur among the normalized
texts of <train_ref.jsonl> (use one fixed training manifest so runs stay comparable). usable = share of clips with CER <= 0.15.
Prints one line per model: WER/CER/usable% per group, and media/all WER (secondary)."""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
import jiwer
from hebrew_text_norm import norm

train_txt = {norm(json.loads(l)['text']) for l in open(sys.argv[1])}

def grp(r, longset):
    s = r['source'] or ''
    if r['audio'] in longset: return 'long'
    if s == 'phone_1': return 'phone'
    if s.startswith('whatsapp') or s == 'shorts': return 'voice'
    return 'media' if s.startswith('media') else 'other'

def sc(rs):
    rs = [x for x in rs if x['ref']]
    if not rs: return None
    R, H = [x['ref'] for x in rs], [x['hyp'] for x in rs]
    ok = sum(jiwer.cer(x['ref'], x['hyp']) <= 0.15 for x in rs)
    return dict(n=len(rs), wer=jiwer.wer(R, H), cer=jiwer.cer(R, H), usable=ok / len(rs))

def table(files):
    rows, longset = [], set()
    for i, f in enumerate(files):
        rr = json.load(open(f))['rows']
        if i > 0: longset |= {r['audio'] for r in rr}
        rows += rr
    G = {}
    for r in rows: G.setdefault(grp(r, longset), []).append(r)
    pool = G.get('voice', []) + G.get('phone', []) + G.get('long', [])
    G['pool'] = pool
    G['novel'] = [r for r in pool if r['ref'] not in train_txt]
    G['rep'] = [r for r in pool if r['ref'] in train_txt]
    G['phone_nov'] = [r for r in G.get('phone', []) if r['ref'] not in train_txt]
    G['voice_nov'] = [r for r in G.get('voice', []) if r['ref'] not in train_txt]
    G['all'] = rows
    return {k: sc(v) for k, v in G.items()}

GR = ['voice', 'phone', 'long', 'pool', 'novel', 'rep', 'phone_nov', 'voice_nov']
if __name__ == '__main__':
    out = {}
    print(f"{'model':28s} " + ' '.join(f"{g:>17s}" for g in GR) + '   media    all')
    for a in sys.argv[2:]:
        name, fs = a.split('=', 1)
        t = table(fs.split(','))
        out[name] = t
        cell = lambda g: (f"{t[g]['wer']:.3f}/{t[g]['cer']:.3f}/{100*t[g]['usable']:3.0f}%" if t.get(g) else '-').rjust(17)
        print(f"{name:28s} " + ' '.join(cell(g) for g in GR)
              + f"   {t['media']['wer'] if t.get('media') else float('nan'):.3f}  {t['all']['wer']:.3f}")
    ns = {g: (out[name][g] or {}).get('n') for g in GR}
    print('n per group (last model):', ns, '| cells = WER/CER/usable% (CER<=0.15)')
    if os.environ.get('JSON_OUT'): json.dump(out, open(os.environ['JSON_OUT'], 'w'), indent=1)
