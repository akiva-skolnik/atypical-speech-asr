"""Build a sherpa --check clips dir from an eval_nemo json (voice+phone rows) and its manifest.
usage: make_check_clips.py <eval.json> <manifest.jsonl> <out_dir>  -> out_dir/voice_eval.json + out_dir/wav/*.wav (symlinks)"""
import sys, json, os
ev, man, out = sys.argv[1:4]
fp = {json.loads(l)['audio']: json.loads(l)['audio_filepath'] for l in open(man)}
os.makedirs(f'{out}/wav', exist_ok=True); res = []
for r in json.load(open(ev))['rows']:
    s = r['source'] or ''
    if not (s.startswith('whatsapp') or s in ('shorts', 'phone_1')): continue
    w = r['audio'].replace('/', '__') + '.wav'
    if not os.path.exists(f'{out}/wav/{w}'): os.symlink(fp[r['audio']], f'{out}/wav/{w}')
    res.append(dict(audio=r['audio'], source=s, ref=r['ref'], hyp=r['hyp'], wav=w))
json.dump(res, open(f'{out}/voice_eval.json', 'w'), ensure_ascii=False, indent=1); print(len(res), 'clips')
