"""Build the unlabeled whatsapp_5-8 transcription set (incl. skip / not_her), converted to 16 kHz mono wav.

usage: build_unlabeled_set.py <list.txt from export_unlabeled.py (no --labels-db)> <labels_all.db> <out_dir>
Writes <out_dir>/unl16k.jsonl: audio, source, status (unlabeled|skip|not_her|labeled_app), duration,
audio_filepath, direction, chat_name, wa_time.
"""
import json, os, sqlite3, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get('DATASET_ROOT', '/data/dataset')
lst, db, out = sys.argv[1:4]
paths = [l.strip() for l in open(lst) if l.strip().endswith(('.opus', '.ogg', '.wav', '.m4a', '.mp3', '.aac'))]
c = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
lab = {r[0]: r[1:] for r in c.execute('select file, skip, not_her, fix_text from labels')}
meta = {r[0]: r[1:] for r in c.execute('select file, direction, chat_name, wa_time from wa_meta')}
os.makedirs(f'{out}/wav', exist_ok=True)


def conv(p):
    dst = f"{out}/wav/{p.replace('/', '__').rsplit('.', 1)[0]}.wav"
    if not os.path.exists(dst):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f'{ROOT}/{p}', '-ac', '1', '-ar', '16000', dst], check=True)
    dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', dst],
                               capture_output=True, text=True).stdout.strip() or 0)
    return dst, dur


with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(conv, paths))
n = {}
with open(f'{out}/unl16k.jsonl', 'w') as f:
    for p, (dst, dur) in zip(paths, res):
        skip, not_her, fix = lab.get(p, (0, 0, None))
        st = 'not_her' if not_her else 'skip' if skip else 'labeled_app' if fix else 'unlabeled'
        d, chat, t = meta.get(p, (None, None, None))
        n[st] = n.get(st, 0) + 1
        f.write(json.dumps(dict(audio=p, source=p.split('/')[0], status=st, duration=round(dur, 2), audio_filepath=dst,
                                direction=d, chat_name=chat, wa_time=t), ensure_ascii=False) + '\n')
print(len(paths), n, 'total min', round(sum(d for _, d in res) / 60, 1))
