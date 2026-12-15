"""Hold out long voice clips as long_eval and write train manifests without them (optionally without media/media2).
Usage: make_long_eval.py <in_train.jsonl> <long_eval_dir> <out_train.jsonl> [--nomedia]
long_eval = voice rows (whatsapp*/shorts) with duration > 15 s and md5('long'+audio) % 100 < 25 (night 2: 24 clips, 7.9 min).
For speed-aug manifests the held-out clips' 0.9x/1.1x copies are dropped too (they share 'audio')."""
import sys, json, hashlib, os
inp, ledir, out = sys.argv[1:4]; nomedia = '--nomedia' in sys.argv
rows = [json.loads(l) for l in open(inp)]
held = lambda r: (r['duration'] > 15 and 'aug' not in r and (r['source'].startswith('whatsapp') or r['source'] == 'shorts')
                  and int(hashlib.md5(('long' + r['audio']).encode()).hexdigest(), 16) % 100 < 25)
le = [r for r in rows if held(r)]; ids = {r['audio'] for r in le}
os.makedirs(ledir, exist_ok=True)
with open(os.path.join(ledir, 'eval.jsonl'), 'w') as f:
    for r in le: f.write(json.dumps(r, ensure_ascii=False) + '\n')
n = 0
with open(out, 'w') as f:
    for r in rows:
        if r['audio'] in ids or (nomedia and r['source'].startswith('media')): continue
        f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print(len(le), 'held out;', n, 'train rows ->', out)
