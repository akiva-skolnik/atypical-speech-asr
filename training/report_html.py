"""REPORT.md + examples.md -> report.html (self-contained). Usage: report_html.py REPORT.md examples.md out.html"""
import sys, markdown
rep, ex, out = sys.argv[1:4]
body = markdown.markdown(open(rep).read(), extensions=['tables', 'fenced_code'])
exb = markdown.markdown(open(ex).read(), extensions=['tables'])
css = """body{font-family:sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;line-height:1.5}
table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #ccc;padding:4px 8px}
pre{background:#f4f4f4;padding:10px;overflow-x:auto}code{background:#f4f4f4}
.ex td:nth-child(3),.ex td:nth-child(4),.ex td:nth-child(5){direction:rtl;text-align:right;font-size:16px}"""
open(out, 'w').write(f'<!doctype html><meta charset="utf-8"><title>ASR report</title><style>{css}</style>{body}<h2>Examples (reference / r4 / v6)</h2><div class="ex">{exb}</div>')
print('ok')
