#!/usr/bin/env bash
# Train every model behind results/ .
# Usage: scripts/train_all.sh <shakespeare|control|arith|ex3>
# GPU indices follow nvidia-smi (PCI bus) order: 0 = RTX 3090, 1 = RTX 4090 on the dev box.
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
PY=${PY:-.venv/bin/python}
FAST=(--dtype bf16 --sdpa --compile)

case "$1" in
  shakespeare)
    export CUDA_VISIBLE_DEVICES=${GPU:-1}
    $PY -m nanoserve.train "${FAST[@]}" --out checkpoints/shakespeare.pt \
      --log results/shakespeare_learned.jsonl --results results/shakespeare_learned.json \
      --sample-out results/sample_shakespeare.txt
    $PY -m nanoserve.train "${FAST[@]}" --rope --out checkpoints/shakespeare_rope.pt \
      --log results/shakespeare_rope.jsonl --results results/shakespeare_rope.json \
      --sample-out results/sample_shakespeare_rope.txt
    ;;
  control)  # the lecture setup exactly: fp32, explicit attention, no compile
    export CUDA_VISIBLE_DEVICES=${GPU:-0}
    $PY -m nanoserve.train --dtype fp32 --log results/shakespeare_fp32_control.jsonl \
      --results results/shakespeare_fp32_control.json
    ;;
  arith)
    export CUDA_VISIBLE_DEVICES=${GPU:-0}
    $PY -m nanoserve.arith pretrain --out checkpoints/arith.pt
    $PY -m nanoserve.sft --base checkpoints/arith.pt --out adapters/sub_sft.pt
    $PY -m nanoserve.sft --base checkpoints/arith.pt --steps 100 --eval-interval 25 \
      --out adapters/sub_sft_weak.pt --results results/arith_sft_weak.json
    $PY scripts/dpo_sweep.py
    $PY scripts/finalize_arith.py
    ;;
  ex3)  # pretrain on TinyStories (one pass, no dropout), then fine-tune on Shakespeare
    export CUDA_VISIBLE_DEVICES=${GPU:-1}
    $PY -m nanoserve.train "${FAST[@]}" --data data/tinystories.txt --dropout 0.0 \
      --max-iters 15000 --eval-interval 1000 --eval-iters 100 --out checkpoints/tinystories.pt \
      --log results/ex3_pretrain.jsonl --results results/ex3_pretrain.json
    for lr in 1e-4 3e-4; do
      $PY -m nanoserve.train "${FAST[@]}" --init-from checkpoints/tinystories.pt --lr "$lr" \
        --out "checkpoints/shakespeare_ft_lr$lr.pt" --log "results/ex3_finetune_lr$lr.jsonl" \
        --results "results/ex3_finetune_lr$lr.json"
    done
    ;;
  *) echo "unknown target $1" >&2; exit 1 ;;
esac
