"""Pick ~N side-by-side examples (ref / best / optional other) from eval jsons, mixing wins and failures.
Usage: report_examples.py best.json [other.json] [--n 30] > examples.md"""
import sys, json, random, jiwer
args = [a for a in sys.argv[1:] if not a.startswith('--')]
n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 30
args = [a for a in args if not a.isdigit()]
best = json.load(open(args[0]))['rows']; other = json.load(open(args[1]))['rows'] if len(args) > 1 else None
idx = [i for i, r in enumerate(best) if r['ref']]
for i in idx: best[i]['w'] = jiwer.wer(best[i]['ref'], best[i]['hyp'] or '∅')
random.seed(0)
voice = [i for i in idx if best[i]['source'].startswith(('whatsapp', 'shorts'))]
media = [i for i in idx if best[i]['source'].startswith('media')]
phone = [i for i in idx if best[i]['source'] == 'phone_1']
def strat(pool, g, m, b):
    good = [i for i in pool if best[i]['w'] <= 0.2]; mid = [i for i in pool if 0.2 < best[i]['w'] <= 0.6]; bad = [i for i in pool if best[i]['w'] > 0.6]
    return random.sample(good, min(g, len(good))) + random.sample(mid, min(m, len(mid))) + random.sample(bad, min(b, len(bad)))
if phone:  # night 3: phone_1 + voice, no media
    pick = strat(phone, 4, 5, 3) + strat(voice, 5, 8, 5)
else:
    pick = strat(voice, 8, 10, 7) + random.sample(media, min(n - 25, len(media)))
hdr = '| # | source | reference | best |' + (' other |' if other else '') + ' WER |'
print(hdr); print('|' + '---|' * (hdr.count('|') - 1))
for k, i in enumerate(pick, 1):
    r = best[i]; o = f" {other[i]['hyp']} |" if other else ''
    print(f"| {k} | {r['source']} | {r['ref']} | {r['hyp'] or '∅'} |{o} {r['w']:.2f} |")
