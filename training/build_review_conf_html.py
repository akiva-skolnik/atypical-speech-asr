"""Review page for unlabeled clips, sortable by confidence; words colored by confidence.
Usage: build_review_conf_html.py <out_dir> <best.jsonl> [compare_label=compare.jsonl]
best.jsonl: transcribe_conf.py output rows (audio, source path in 'src' or audio_filepath, hyp, conf, conf_min, words, status, ...).
Audio: copies the original file (opus) from $DATASET_ROOT/<audio> into <out_dir>/audio/ (self-contained folder)."""
import sys, json, os, shutil, html
ROOT = os.environ.get('DATASET_ROOT', '/data/dataset')
out, best = sys.argv[1:3]
cmp = sys.argv[3].split('=', 1) if len(sys.argv) > 3 else None
rows = [json.loads(l) for l in open(best)]
cmpd = {json.loads(l)['audio']: json.loads(l) for l in open(cmp[1])} if cmp else {}
os.makedirs(out, exist_ok=True)


def col(c):  # red (0) -> green (1)
    c = max(0.0, min(1.0, c if c == c else 0.0))
    return f'hsl({int(120 * c)},70%,{88 - 10 * c:.0f}%)'


trs = []
for r in sorted(rows, key=lambda r: r['conf']):
    a = r['audio']; dst = os.path.join(out, 'audio', a)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(os.path.join(ROOT, a), dst)
    words = ' '.join(f'<span style="background:{col(c)}" title="{c}">{html.escape(w)}</span>' for w, c in r['words'])
    nb = ''.join(f'<li>{html.escape(t)} <small>({s})</small></li>' for t, s in r.get('nbest', [])[1:])
    c2 = html.escape(cmpd.get(a, {}).get('hyp', '')) if cmp else None
    trs.append(f'<tr data-conf="{r["conf"]}" data-dur="{r.get("duration", 0)}" data-status="{r.get("status", "")}">'
               f'<td>{r["conf"]:.3f}<br><small>min {r["conf_min"]:.2f}</small></td>'
               f'<td><small>{html.escape(a)}<br>{r.get("duration", 0):.0f}s · <b>{r.get("status", "")}</b> · {html.escape(str(r.get("chat") or ""))}</small><br>'
               f'<audio controls preload="none" src="audio/{html.escape(a)}"></audio></td>'
               f'<td dir="rtl" class="t">{words}{"<details><summary>n-best</summary><ol dir=rtl>" + nb + "</ol></details>" if nb else ""}</td>'
               + (f'<td dir="rtl" class="t">{c2}</td>' if cmp else '') + '</tr>')
head = ('<th onclick="srt(\'conf\')">conf ⇅</th><th onclick="srt(\'dur\')">clip ⇅</th><th>best model (word color = confidence)</th>'
        + (f'<th>{html.escape(cmp[0])}</th>' if cmp else ''))
page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Unlabeled review</title>
<style>body{{font-family:sans-serif;margin:1em}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:4px;vertical-align:top}}
th{{cursor:pointer;background:#eee}}.t{{font-size:1.15em;line-height:1.7}}audio{{width:260px}}</style></head><body>
<h2>Unlabeled whatsapp_5-8 clips ({len(rows)}) — sorted by model confidence (low first)</h2>
<p>conf = mean entropy-based word confidence (0-1). Status from labels_all.db: unlabeled / skip (you marked "not understood") / not_her.
Filter: <select onchange="flt(this.value)"><option value="">all</option><option>unlabeled</option><option>skip</option><option>not_her</option></select></p>
<table><thead><tr>{head}</tr></thead><tbody id="b">{"".join(trs)}</tbody></table>
<script>
let dir={{}};
function srt(k){{const b=document.getElementById('b');dir[k]=-(dir[k]||-1);
[...b.rows].sort((x,y)=>dir[k]*(parseFloat(x.dataset[k])-parseFloat(y.dataset[k]))).forEach(r=>b.appendChild(r));}}
function flt(v){{for(const r of document.getElementById('b').rows)r.style.display=(!v||r.dataset.status.startsWith(v))?'':'none';}}
</script></body></html>'''
open(os.path.join(out, 'index.html'), 'w').write(page)
print('wrote', os.path.join(out, 'index.html'), len(rows), 'rows')
