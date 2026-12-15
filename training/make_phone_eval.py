"""Pinned eval split of the phone-app recordings: phone_1 rows with md5('phone'+audio) % 100 < 40.
Usage: make_phone_eval.py <dataset.jsonl> <out eval_phone.txt> [<base eval list> <out combined list>]"""
import sys, json, hashlib
rows = [json.loads(l) for l in open(sys.argv[1])]
ph = sorted(r['audio'] for r in rows if r['audio'].startswith('phone_1/')
            and int(hashlib.md5(('phone' + r['audio']).encode()).hexdigest(), 16) % 100 < 40)
open(sys.argv[2], 'w').write('\n'.join(ph) + '\n')
print(len(ph), 'phone eval of', sum(r['audio'].startswith('phone_1/') for r in rows))
if len(sys.argv) > 4:
    base = [l.strip() for l in open(sys.argv[3]) if l.strip()]
    open(sys.argv[4], 'w').write('\n'.join(base + ph) + '\n')
