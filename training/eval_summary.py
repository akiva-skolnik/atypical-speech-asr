"""Print summary of eval json(s) incl. pooled 'voice' (whatsapp_* + shorts) group. Usage: eval_summary.py a.json [b.json ...]"""
import sys, json, jiwer
for f in sys.argv[1:]:
    d = json.load(open(f)); rows = [r for r in d['rows'] if r['ref']]
    g = lambda rs: (len(rs), round(jiwer.wer([r['ref'] for r in rs], [r['hyp'] for r in rs]), 3), round(jiwer.cer([r['ref'] for r in rs], [r['hyp'] for r in rs]), 3))
    voice = [r for r in rows if r['source'].startswith(('whatsapp', 'shorts'))]
    words = [r for r in rows if r['source'].startswith('media')]
    print(f.split('/')[-1], 'all', g(rows), 'voice', g(voice), 'media', g(words))
