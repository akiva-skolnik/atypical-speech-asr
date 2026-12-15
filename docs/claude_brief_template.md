# Overnight training brief (template)

Put this file in the repo on the GPU instance as `CLAUDE.md` and fill in the `<…>` parts. Claude Code reads it when it
starts. Our briefs grew from night to night: start each night with a short "what changed since last night" section,
and keep the rules below.

---

## Goal
`<Name>` is a `<language>` speaker with atypical speech. The goal is a recognizer that makes `<name>` understandable to
**people who don't know them**: friends reading their voice notes as text, strangers in daily life. Family already
understands them.

So the target is usefulness to an outsider: would someone who doesn't know them get the message? Word error rate is
only a proxy. Everyday requests, names and common phrases matter more than long rare sentences. Generalizing to new
sentences matters more than winning on repeated phrases.

Model: fine-tune `<base model>` (NeMo). It must stay the same size and architecture, because it runs on
`<phone model>`. Export the best model with `tools/export_sherpa_onnx.py`, and check it with its `--check`.

You have full freedom: edit any script, write new ones, change the approach. Measure honestly: I will check the
results myself on recordings you haven't seen.

## Environment
- `<instance type, GPU, RAM, disks>`. Which disk is wiped when the instance stops; where the venv and checkpoints live.
- How to recreate the environment if it's missing (`git clone`, `uv sync`…).
- Known pitfalls (e.g. environment variables NeMo needs).
- The dataset: `<bucket path>`, synced to `<local path>`. `dataset.jsonl` rows: `{"audio", "sentence"}`, audio paths
  relative to the dataset root; the top folder is the source.

## Data
- The sources (top folders) and what each one is: natural voice notes, prompted recordings, phone dictation, calls…
  Not all equally useful: find out which help and which hurt.
- How the labels were made (e.g. "mostly what they said; a clearly mispronounced word written as the intended word,
  up to a point").
- Unlabeled clips and the labeling DB (skip = not understood: a hard test set, not for training; not_her = someone else).
- Label fixes: log every change in `label_fixes.jsonl` (file, old, new, reason, confidence). Apply them in the export
  step; never edit the dataset in place.

## Evaluation (keep these rules)
- **Pinned eval lists.** Use the same eval list every night (`--eval-list`), so runs are comparable. After every dataset
  rebuild, check that all pinned clips are still there under the same path: a rename silently moves eval clips into
  training.
- **Re-score the deployed model** on tonight's references as the baseline. Don't reuse old numbers: references change
  when labels are fixed.
- **One normalization** for every run (`training/hebrew_text_norm.py`).
- Report per source, and separately:
  - the real-use subsets (voice notes, phone dictation);
  - a **novel** subset: eval clips whose text never appears in training;
  - a usefulness proxy: the share of clips with character error ≤ 0.15.
- Your own judgment on ~30 examples: would an outsider understand? Say it's your judgment.
- Every transcription you hand over carries a confidence score (per clip, per word where possible).

## Ideas (you decide; data is usually the bottleneck)
- More real-use data, upweighted (watch the novel subset for overfitting).
- Mild channel augmentation that keeps the voice intact (`tools/augment.py`; no pitch shift, no heavy masking).
- Weight averaging of runs on the same data (not just checkpoints).
- Out-of-fold predictions to find bad labels (a model can't find bad labels in its own training data).
- A learning curve (50/75/100% of the data) to see whether more labeling still pays.

## Running the night
- Work until `<time, timezone>`. Leave 30 minutes for the report, the upload and shutdown.
- I'm not watching. Make the call yourself and note it in `EXPERIMENTS.md`.
- You may be resumed after a restart. Each time, first read `EXPERIMENTS.md` and check what's running (`nvidia-smi`,
  `pgrep -af python`). Know what every GPU process is before starting or killing anything.
- Kill runs that are stuck or not worth finishing (no log lines for ~15 min, NaN loss, clearly worse with no trend), and
  log why.
- Launch training with `nohup … > log 2>&1 &`.
- Keep runs short enough to learn something from each one.
- Keep a "Current state / next steps" section at the top of `EXPERIMENTS.md`.
- Don't dump whole logs into context: `tail`, `grep`, short summaries.
- **Back up as you go:** upload each new best model and `EXPERIMENTS.md` to `<bucket>` right away.
- Check `df -h` before big writes.
- Privacy: private recordings of a vulnerable person. Private bucket only; nothing on public hubs.
- Shutdown: upload everything worth keeping (models, reports, manifests, label fixes), push git, then `sudo shutdown now`.

## Morning report (`REPORT.md` + `report.html`, uploaded)
1. **Data:** what you checked, broken audio, counts kept and dropped per source, label fixes applied or proposed.
2. **Results:** baseline vs. best, per source, real use, novel, usable-%.
3. **~30 examples** (reference / best / deployed), wins and failures.
4. **What helped, what didn't, what to try next,** which clips are most worth labeling next.
5. **Where the best model and the phone export are,** and the exact commands to reproduce them.
6. **Lessons:** anything I should know.
