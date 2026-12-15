"""Offline speed perturbation (resample-style: tempo+pitch, like Kaldi/NeMo speed aug) for voice rows.
Usage: make_speed_aug.py <in_train.jsonl> <out_train.jsonl> <aug_dir> [rates=0.9,1.1]
out = all input rows (once) + for each voice row (whatsapp*/shorts/phone_1) one copy per rate."""
import sys, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
inp, out, adir = sys.argv[1:4]; rates = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '0.9,1.1').split(',')]
rows = [json.loads(l) for l in open(inp)]
jobs = []
for r in rows:
    if r['source'].startswith('whatsapp') or r['source'] in ('shorts', 'phone_1'):
        for s in rates:
            dst = os.path.join(adir, f'sp{s}', r['audio'] + '.wav')
            jobs.append((r, s, dst))
def run(j):
    r, s, dst = j
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run(['nice', 'ffmpeg', '-v', 'error', '-y', '-i', r['audio_filepath'], '-af', f'asetrate={int(16000*s)},aresample=16000',
                        '-ac', '1', '-ar', '16000', dst], check=True)
    return dict(r, audio_filepath=dst, duration=round(r['duration'] / s, 3), aug=f'sp{s}')
with ThreadPoolExecutor(3) as ex: aug = list(ex.map(run, jobs))
with open(out, 'w') as f:
    for r in rows + aug: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(rows), 'rows +', len(aug), 'speed copies')
