#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: bash $0 <GPU_ID> [stratified_128|all_358]" >&2
  exit 1
fi

GPU_ID="$1"
EVAL_MODE="${2:-stratified_128}"
if [ "$EVAL_MODE" != "stratified_128" ] && [ "$EVAL_MODE" != "all_358" ]; then
  echo "Invalid eval mode: $EVAL_MODE (expected stratified_128 or all_358)" >&2
  exit 1
fi

# Strict GPU pre-flight check (per AGENTS.md)
GPU_INFO="$(nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits)"
echo "Target GPU $GPU_ID: $GPU_INFO"
MEM_USED="$(echo "$GPU_INFO" | awk -F',' '{gsub(/ /,"",$2); print $2}')"
MEM_TOTAL="$(echo "$GPU_INFO" | awk -F',' '{gsub(/ /,"",$3); print $3}')"

ALLOW_SHARED_GPU="${ALLOW_SHARED_GPU:-0}"
MEM_FREE=$((MEM_TOTAL - MEM_USED))

if [ "$MEM_TOTAL" -lt 30000 ]; then
  echo "ABORT: GPU $GPU_ID has ${MEM_TOTAL} MiB total VRAM (< 30000 MiB required for bf16 70k)." >&2
  exit 1
fi

ACTIVE_PIDS="$(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid --format=csv,noheader | xargs)"
if [ "$ALLOW_SHARED_GPU" = "1" ]; then
  if [ "$MEM_FREE" -lt 40000 ] || [ "$MEM_USED" -gt 4000 ]; then
    echo "ABORT: GPU $GPU_ID has ${MEM_USED} MiB in use (${MEM_FREE} MiB free; need >= 40000 MiB free and <= 4000 MiB used even with ALLOW_SHARED_GPU=1)." >&2
    exit 1
  fi
  if [ -n "$ACTIVE_PIDS" ]; then
    echo "WARN: ALLOW_SHARED_GPU=1; proceeding on GPU $GPU_ID (${MEM_FREE} MiB free) despite active compute processes: $ACTIVE_PIDS" >&2
  fi
else
  if [ "$MEM_USED" -gt 1000 ]; then
    echo "ABORT: GPU $GPU_ID already has ${MEM_USED} MiB VRAM in use (> 1000 MiB)." >&2
    exit 1
  fi
  if [ -n "$ACTIVE_PIDS" ]; then
    echo "ABORT: GPU $GPU_ID has active compute processes: $ACTIVE_PIDS" >&2
    exit 1
  fi
fi

OWN_GPU_PROCS="$(ps -u "$(whoami)" -o pid=,cmd= | grep -E 'llm_finetune|vllm serve|profile_nll_diag_a' | grep -v grep || true)"
if [ -n "$OWN_GPU_PROCS" ]; then
  echo "ABORT: $(whoami) already has running GPU job(s):" >&2
  echo "$OWN_GPU_PROCS" >&2
  exit 1
fi

PLAN_DIR="/home/cthou/NAS2/cthou/llme/docs/twin500/2026-12-18-target-profile-ft-plan"
TRAIN_FILE="/home/cthou/NAS2/cthou/llme/ref/twin500_sd/finetune/train_64_target_full_compact.jsonl"
VAL_FILE="/home/cthou/NAS2/cthou/llme/ref/twin500_sd/finetune/val_8_full_compact.jsonl"

echo "=== [1/2] Launching Arm 1 FT-64-target (Answer-Only) on GPU $GPU_ID ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" TWIN500_ANSWER_ONLY=1 /home/cthou/NAS2/cthou/llm/bin/llm-ctl finetune qwen3.5-9b \
  --train-file "$TRAIN_FILE" \
  --val-file "$VAL_FILE" \
  --as qwen3.5-9b-twin500-ft64-target-answer-only \
  --gpu "$GPU_ID" \
  --precision bf16 \
  --lora-r 16 \
  --lora-alpha 16 \
  --lora-dropout 0.0 \
  --epochs 3 \
  --batch-size 1 \
  --grad-accum 4 \
  --lr 2e-4 \
  --max-seq-len 70000 \
  --seed 42 \
  --exp-ref "llme#exp-twin500-sd-ft64-target-ao"

echo "=== [2/2] Running Diagnostic A (Profile-NLL, eval_mode=$EVAL_MODE) on GPU $GPU_ID ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" /home/cthou/NAS2/cthou/llm/envs/finetune/bin/python \
  "$PLAN_DIR/profile_nll_diag_a.py" \
  --eval-mode "$EVAL_MODE"

echo "=== Arm 1 + Diagnostic A Completed ==="
