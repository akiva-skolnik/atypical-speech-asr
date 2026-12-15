"""transcribe_conf.py output -> pseudo_labels csv (file,finetuned,confidence; bare file name) + status/source columns at the end.
usage: write_pseudo_csv.py <unl_x.jsonl> <out.csv>"""
import sys, json, csv
rows = [json.loads(l) for l in open(sys.argv[1])]
with open(sys.argv[2], 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['file', 'finetuned', 'confidence', 'conf_min', 'status', 'source', 'audio'])
    for r in sorted(rows, key=lambda r: r['conf']):
        w.writerow([r['audio'].split('/')[-1], r['hyp'], r['conf'], r.get('conf_min'), r['status'], r['source'], r['audio']])
print(len(rows), 'rows ->', sys.argv[2])
