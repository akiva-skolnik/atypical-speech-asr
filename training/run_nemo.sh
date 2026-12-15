#!/bin/bash
# usage: run_nemo.sh <name> <manifest_dir> [extra hydra overrides]
N=$1; M=$2; shift 2
# runs named *specaug* get light SpecAugment (2 freq + 2 time masks); default none
case "$N" in *specaug*) FM=${FM:-2}; TM=${TM:-2};; esac
# INIT=<path.nemo> starts from a local .nemo instead of the HF base model
if [ -n "$INIT" ]; then INITARG="+init_from_nemo_model=$INIT"; else INITARG="+init_from_pretrained_model=thewh1teagle/parakeet-tdt-0.6b-v3-he"; fi
cd /opt/dlami/nvme/nemo-speech
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True env -u LD_LIBRARY_PATH -u CUDA_HOME -u NUMBA_CUDA_DRIVER .venv/bin/python examples/asr/speech_to_text_finetune.py \
  --config-path=conf/asr_finetune --config-name=speech_to_text_finetune \
  $INITARG +model.freeze_encoder=false \
  model.train_ds.manifest_filepath=$M/train.jsonl model.validation_ds.manifest_filepath=$M/eval.jsonl \
  model.train_ds.batch_size=2 model.validation_ds.batch_size=4 model.train_ds.num_workers=6 model.validation_ds.num_workers=2 \
  model.train_ds.pin_memory=false trainer.accelerator=gpu trainer.devices=1 trainer.precision=bf16-mixed \
  trainer.accumulate_grad_batches=8 trainer.max_steps=1500 trainer.val_check_interval=1.0 \
  trainer.check_val_every_n_epoch=2 \
  model.optim.lr=5e-5 model.optim.sched.min_lr=1e-7 model.optim.sched.warmup_steps=20 \
  exp_manager.exp_dir=/opt/dlami/nvme/checkpoints/h exp_manager.name=$N \
  ++exp_manager.checkpoint_callback_params.always_save_nemo=false ++exp_manager.checkpoint_callback_params.save_last=false \
  ++exp_manager.checkpoint_callback_params.save_top_k=${TOPK:-1} ++exp_manager.checkpoint_callback_params.save_weights_only=true ++exp_manager.checkpoint_callback_params.monitor=val_wer ++exp_manager.checkpoint_callback_params.mode=min \
  model.spec_augment.freq_masks=${FM:-0} model.spec_augment.time_masks=${TM:-0} "$@"
