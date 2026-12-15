"""Pre-generate channel-augmented copies (tools/augment.py chain, no speed: speed copies already exist) of voice/phone rows.
Usage: make_chan_aug.py <in_train.jsonl> <out_train.jsonl> <aug_dir> [--copies 1] [--noise-dir DIR] [--seed 17]
out = all input rows + K augmented copies of every ORIGINAL (non-aug) whatsapp*/shorts/phone_1 row (same text, aug='chanK')."""
import sys, os, json, glob, argparse, hashlib
import numpy as np, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import augment as A
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('adir')
ap.add_argument('--copies', type=int, default=1); ap.add_argument('--noise-dir'); ap.add_argument('--seed', type=int, default=17)
a = ap.parse_args()
CHAIN = [c for c in A.CHAIN if c[0] != 'speed']
def init():
    if a.noise_dir: A.NOISE_FILES.extend(glob.glob(os.path.join(a.noise_dir, '**', '*.wav'), recursive=True))
def run(job):
    r, k, dst = job
    if not os.path.exists(dst):
        rng = np.random.default_rng(int(hashlib.md5(f"{a.seed}|{r['audio']}|{k}".encode()).hexdigest()[:8], 16))
        x, sr = sf.read(r['audio_filepath'], dtype='float32'); assert sr == 16000
        y = x
        for _ in range(5):  # make sure at least one effect fired
            y = A.augment(x, rng, CHAIN)
            if y is not x: break
        os.makedirs(os.path.dirname(dst), exist_ok=True); sf.write(dst, np.clip(y, -1, 1), 16000)
    return dict(r, audio_filepath=dst, aug=f'chan{k}', duration=round(sf.info(dst).duration, 3))
rows = [json.loads(l) for l in open(a.inp)]
jobs = [(r, k, os.path.join(a.adir, f'chan{k}', r['audio'] + '.wav')) for r in rows if 'aug' not in r
        and (r['source'].startswith('whatsapp') or r['source'] in ('shorts', 'phone_1')) for k in range(a.copies)]
with ProcessPoolExecutor(6, initializer=init) as ex: aug = list(ex.map(run, jobs, chunksize=8))
with open(a.out, 'w') as f:
    for r in rows + aug: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(rows), 'rows +', len(aug), 'channel-aug copies; noise dir:', a.noise_dir or 'synthetic')
