# Personal speech recognition for atypical speech (Hebrew)

How we built a speech recognizer for one person whose speech strangers find hard to understand: a young Hebrew speaker
with Down syndrome. Her family understands her; the goal is that friends reading her WhatsApp voice notes, a bus driver
or a cashier can understand her too. The model runs on her phone (see
[atypical-speech-keyboard](https://github.com/akiva-skolnik/atypical-speech-keyboard)). Labels come from family and friends in
[speech-labeling-app](https://github.com/akiva-skolnik/speech-labeling-app).

This repo is the recipe: data preparation, fine-tuning, evaluation, export to the phone, the weekly phone → labeling
loop, and how we ran the training nights with an AI agent ([Claude Code](https://claude.com/claude-code)) doing the work.
It contains no recordings, labels or models: those are one person's private data.

## What we got (one speaker, about 3,000 labeled clips, 3 training nights)

| | word error rate | "usable" (char. error ≤ 0.15) |
|---|---|---|
| Off-the-shelf Hebrew model, her WhatsApp voice notes | 0.82 | — |
| Fine-tuned, her WhatsApp voice notes | 0.30 | ~50% |
| Fine-tuned, her real dictation through the phone's mic | 0.24 | 55% |

"Usable" is our proxy for "an outsider gets the message". Short everyday requests mostly come out right. Long rambling
notes still have a few wrong words, mostly near-homophones and names.

## The recipe

- **Base model:** [`thewh1teagle/parakeet-tdt-0.6b-v3-he`](https://huggingface.co/thewh1teagle/parakeet-tdt-0.6b-v3-he)
  (NVIDIA Parakeet TDT 0.6B, Hebrew). Full fine-tune with NeMo, LR 2e-4, 3000 steps, batch 2×8, bf16, on one 24 GB GPU
  (~80 min).
- **Data:** her WhatsApp voice notes (most of it), dictation recorded by the phone app, and a few other sources. Each
  clip labeled by a person, with the model's suggestion as a starting point (starting from the day we got a useful model).
- **What helped:** see [docs/LESSONS.md](docs/LESSONS.md). Mainly real-use recordings (75 phone dictations cut phone
  error from 0.40 to 0.24), speed perturbation, and averaging the weights of runs on the same data ("soups").
- **On the phone:** exported to sherpa-onnx int8 (MatMul only). Same accuracy as on the GPU, about 1 s for a 5 s
  utterance on a 2018 S9+ phone.

## Scripts

| step | script |
|---|---|
| Labels → dataset (dedup by audio content, original recordings) | `training/labels_db_to_jsonl.py`, `training/build_clean_dataset.py` |
| Dataset → NeMo manifests (16 kHz cache, stable hash split, pinned eval lists, label fixes) | `training/jsonl_to_nemo_manifests.py` |
| Text normalization used for training and scoring | `training/hebrew_text_norm.py` |
| Augmentation (speed copies; mild channel effects: phone-mic EQ, room, Opus, noise) | `training/make_speed_aug.py`, `tools/augment.py` |
| Train | `training/run_nemo.sh` |
| Weight averaging ("soup") | `training/soup.py`, `training/avg_ckpts.py` |
| Evaluate (WER/CER per source, voice subset) | `training/eval_nemo.py`, `training/voice_score.py`, `training/eval_summary.py` |
| Transcribe with confidence (word entropy, beam n-best) | `training/transcribe_conf.py` |
| Review pages (audio players, sorted by confidence) | `training/build_review_conf_html.py`, `training/report_html.py` |
| Export for the phone + check | `tools/export_sherpa_onnx.py` (`--check`), `tools/score_phone_bench.py` |
| Phone → labeling, weekly (USB file transfer, no adb) | `tools/phone_sync.py`, `tools/phone_report.py`, `tools/labeling_server.py` |
| WhatsApp backup → who sent each note, chat context | `tools/whatsapp_db_match.py`, `tools/wa_meta_to_labels_db.py` |

Settings (paths, app id, server) go in `.env` (see `.env.example`). Several training scripts still assume the paths of
our cloud instance (`/opt/dlami/nvme`, `/data/dataset`): read them before running.

## Training with Claude

You don't have to train by hand. We rented a GPU instance for a night, gave Claude Code a written brief, and read its report
in the morning. That's how a family without an ML engineer on call can keep improving the model.
- [docs/claude_brief_template.md](docs/claude_brief_template.md): the brief: goal, data, rules for honest measurement,
  how to run the night, what to report.
- [docs/LESSONS.md](docs/LESSONS.md): what the nights found, and the mistakes that the brief's rules now prevent.

## Privacy

The recordings, the labels and the trained model are personal data of a vulnerable person. Keep them private: a
private bucket, a private server behind HTTPS, nothing on public model hubs. The tools here keep other people's voice
notes out of the dataset, and never upload them.

## License

MIT (see LICENSE).
