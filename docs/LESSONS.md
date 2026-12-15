# Lessons

From three overnight training sessions and two weeks of real use, for one speaker with atypical speech (Hebrew).

## Data
- **Data beats tuning.** Learning-rate sweeps, SpecAugment and per-source weighting mostly tied. New labels moved the
  numbers.
- **Real-use recordings are worth the most per clip.** 75 short dictations recorded through the phone app cut the error
  on phone dictation from 0.40 to 0.24, and the gain held on sentences never seen in training. The phone mic and the
  kind of request matter, not just the voice.
- **Single words repeated after a text-to-speech app hurt** the natural-speech results. Their labels follow the prompt
  more than what was said.
- **Check who is speaking.** Unlabeled WhatsApp folders mix the speaker's notes with everyone else's. A WhatsApp backup
  from the speaker's phone (sent vs. received) separates them exactly. A heuristic on the phone ("the mic was used as
  long as the note") was right about 97% of the time.
- **A model can't find bad labels in its own training data:** it just repeats them back. Look at the eval clips with
  the highest error instead, since the model never trained on those. Or train two models on halves and let each score
  the other half.

## Training
- **Full fine-tune** of a 0.6B transducer on ~3,000 clips works fine on one 24 GB GPU in ~80 minutes.
- **Speed perturbation** (0.9 / 1.1 copies) helped; **SpecAugment masking didn't.** Channel augmentation (phone-mic EQ,
  room, Opus, noise) tied on its own, but made a different model that helped in a soup.
- **Soups** (averaging weights of runs from the same base) beat each single run, but only if every partner saw the
  target data. Averaging with an older model that never heard phone audio undid the phone gain.
- **A bigger Hebrew base wasn't better:** a model trained on 8,400 hours of Hebrew did no better zero-shot on her speech,
  and plateaued higher after fine-tuning.
- **An LLM correction layer** (the model's n-best + confidence + chat context) gave only small gains in our tests, so we
  dropped it for now.

## Measuring
- **Pin the eval lists, and re-check them after every dataset rebuild.** Deduplication renamed some eval clips once,
  and they silently moved into training.
- **Score the deployed model on tonight's references.** Labels get fixed, so old numbers drift.
- **Report a "novel sentences" subset and a usefulness proxy** (character error ≤ 0.15), not just the overall word
  error rate. Small test sets (~50 clips) are noisy: treat differences under ~3 points as ties.

## On the phone
- **sherpa-onnx int8 (MatMul-only) matched the GPU model.** A full int8 quantization cost 3.5 points.
- **Keep the model loaded only while it's used.** A background service keeps the app alive, so the model otherwise sits
  in memory (~1 GB) all day.
- **Samsung turns accessibility services off after a force-stop.** With `WRITE_SECURE_SETTINGS` (granted once over adb)
  the app turns its own service back on.
- **USB "File transfer" mode is enough** for the weekly sync, so parental controls that block developer options don't
  get in the way.

## Working with an agent overnight
- A written brief with fixed evaluation rules made the nights comparable and honest. Most rules in the template were
  added after a real mistake.
- Ask for a short "current state" section at the top of the log. Sessions restart, and the next one needs to know what
  is running.
- Ask for backups as it goes. Instances die, and local disks are wiped when they stop.
