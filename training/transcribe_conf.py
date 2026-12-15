"""Transcribe clips with a NeMo TDT model and attach confidence scores (and optional beam n-best).

usage: transcribe_conf.py <model .nemo|.ckpt> <in.jsonl> <out.jsonl> [--device cuda|cpu] [--beam N] [--nbest K]
in.jsonl rows need "audio_filepath" (16 kHz mono wav) or "wav"; all other fields are copied through.

Output per row (added fields):
  hyp            best transcript (greedy, or beam best if --beam)
  conf           clip confidence = mean word confidence (entropy-based, NeMo confidence_cfg; 0..1, higher = surer)
  conf_min       lowest word confidence
  words          [[word, conf], ...]
  nbest          (only with --beam and --nbest>1) [[text, score], ...] for an LLM layer
Word confidences come from a greedy pass (TDT beam search does not return per-word confidence).
"""
import argparse, json, os, sys
import torch
import nemo.collections.asr as nemo_asr
from omegaconf import open_dict

BASE = 'thewh1teagle/parakeet-tdt-0.6b-v3-he'


def load(m, device):
    if m.endswith('.nemo'):
        model = nemo_asr.models.ASRModel.restore_from(m, map_location='cpu')
    elif m.endswith('.ckpt'):
        model = nemo_asr.models.ASRModel.from_pretrained(BASE, map_location='cpu')
        model.load_state_dict(torch.load(m, map_location='cpu', weights_only=False)['state_dict'], strict=False)
    else:
        model = nemo_asr.models.ASRModel.from_pretrained(m, map_location='cpu')
    return model.eval().to(device)


def set_decoding(model, beam=0, nbest=1, conf=True):
    dc = model.cfg.decoding
    with open_dict(dc):
        if beam:
            dc.strategy = 'beam'; dc.beam.beam_size = beam; dc.beam.return_best_hypothesis = nbest <= 1
        else:
            dc.strategy = 'greedy_batch'
        if not conf and dc.get('confidence_cfg') is not None:  # beam: TDT beam returns no frame confidence -> must be off
            dc.confidence_cfg.preserve_frame_confidence = False; dc.confidence_cfg.preserve_token_confidence = False
            dc.confidence_cfg.preserve_word_confidence = False
        if conf:
            dc.confidence_cfg = dict(preserve_frame_confidence=True, preserve_token_confidence=True,
                                     preserve_word_confidence=True, exclude_blank=True, aggregation='mean',
                                     method_cfg=dict(name='entropy', entropy_type='tsallis', alpha=0.5, entropy_norm='exp'))
    model.change_decoding_strategy(dc, verbose=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--beam', type=int, default=0); ap.add_argument('--nbest', type=int, default=1)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--local-attn', action='store_true', help='limited-context attention [128,128] for very long clips (>~60 s)')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp)]
    paths = [r.get('audio_filepath') or r['wav'] for r in rows]
    model = load(a.model, a.device)
    if a.local_attn:
        model.change_attention_model('rel_pos_local_attn', [128, 128]); model.change_subsampling_conv_chunking_factor(1)

    set_decoding(model, conf=True)
    with torch.inference_mode():
        hyps = model.transcribe(paths, batch_size=a.batch, return_hypotheses=True, verbose=False)
    if isinstance(hyps, tuple): hyps = hyps[0]
    for r, h in zip(rows, hyps):
        words = h.text.split()
        wc = [float(c) for c in (h.word_confidence or [])]
        if len(wc) != len(words): wc = (wc + [float('nan')] * len(words))[:len(words)]
        r['hyp'] = h.text; r['hyp_greedy'] = h.text
        good = [c for c in wc if c == c]
        r['conf'] = round(sum(good) / len(good), 4) if good else 0.0
        r['conf_min'] = round(min(good), 4) if good else 0.0
        r['words'] = [[w, round(c, 3)] for w, c in zip(words, wc)]
        r['decoding'] = 'greedy'

    if a.beam:
        set_decoding(model, beam=a.beam, nbest=a.nbest, conf=False)
        with torch.inference_mode():
            bh = model.transcribe(paths, batch_size=a.batch, return_hypotheses=True, verbose=False)
        if isinstance(bh, tuple): bh = bh[0]
        for r, h in zip(rows, bh):
            if a.nbest > 1:  # NBestHypotheses
                lst = h if isinstance(h, list) else (getattr(h, 'n_best_hypotheses', None) or [h])
                lst = sorted(lst, key=lambda x: -float(x.score))[:a.nbest]
                r['nbest'] = [[x.text, round(float(x.score), 3)] for x in lst]
                r['hyp'] = lst[0].text
            else:
                r['hyp'] = h.text; r['beam_score'] = round(float(h.score), 3)
                r['beam_ntok'] = len(h.y_sequence) if h.y_sequence is not None else 0
            r['decoding'] = f'beam{a.beam}'

    with open(a.out, 'w') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('wrote', len(rows), 'rows ->', a.out, file=sys.stderr)


if __name__ == '__main__':
    main()
