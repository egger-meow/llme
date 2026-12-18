#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-3}"
EVAL_MODE="${2:-stratified_128}"
PORT="${3:-8768}"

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
  echo "ABORT: GPU $GPU_ID has ${MEM_TOTAL} MiB total VRAM (< 30000 MiB required)." >&2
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
ADAPTER="qwen3.5-9b-twin500-ft64-target-answer-only"
RUN_NAME="qwen35-9b-ft64-target-answer-only-t0-nothink"
VLLM_PID=""
SKIP_DIAG_A="${SKIP_DIAG_A:-0}"
API_KEY_FILE="${HOME}/.config/lab-llm/api-key"

if [ ! -s "$API_KEY_FILE" ]; then
  echo "ABORT: Missing or empty API key file: $API_KEY_FILE" >&2
  exit 1
fi
API_KEY="$(tr -d '\r\n' < "$API_KEY_FILE")"
if [ -z "$API_KEY" ]; then
  echo "ABORT: API key file is empty after stripping whitespace: $API_KEY_FILE" >&2
  exit 1
fi

cleanup() {
  if [ -n "$VLLM_PID" ]; then
    echo "Stopping vLLM server (PID $VLLM_PID)..."
    if kill -0 "$VLLM_PID" 2>/dev/null; then
      kill -INT "$VLLM_PID" 2>/dev/null || true
      for _ in $(seq 1 20); do
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
          break
        fi
        sleep 1
      done
    fi
    if kill -0 "$VLLM_PID" 2>/dev/null; then
      kill -TERM "$VLLM_PID" 2>/dev/null || true
      /home/cthou/NAS2/cthou/llm/bin/llm-ctl stop "$PORT" || true
      sleep 2
    fi
    wait "$VLLM_PID" 2>/dev/null || true
    VLLM_PID=""
  fi
}
trap cleanup EXIT

if [ "$SKIP_DIAG_A" = "1" ]; then
  echo "=== [1/3] Skipping Diagnostic A (SKIP_DIAG_A=1) ==="
else
  echo "=== [1/3] Running Diagnostic A (Profile-NLL, eval_mode=$EVAL_MODE) on GPU $GPU_ID ==="
  CUDA_VISIBLE_DEVICES="$GPU_ID" /home/cthou/NAS2/cthou/llm/envs/finetune/bin/python \
    "$PLAN_DIR/profile_nll_diag_a.py" \
    --eval-mode "$EVAL_MODE"
  sleep 5
fi

echo "=== [2/3] Launching vLLM server ($ADAPTER) on GPU $GPU_ID port $PORT ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" /home/cthou/NAS2/cthou/llm/bin/llm-ctl serve qwen3.5-9b \
  --with-lora "$ADAPTER" \
  --gpu "$GPU_ID" --port "$PORT" \
  --max-model-len 65536 --gpu-mem 0.78 --max-num-seqs 4 \
  > "$PLAN_DIR/vllm_ft64_target.log" 2>&1 &
VLLM_PID=$!

READY=0
for attempt in $(seq 1 180); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ABORT: vLLM process exited unexpectedly. Tail of $PLAN_DIR/vllm_ft64_target.log:" >&2
    tail -n 30 "$PLAN_DIR/vllm_ft64_target.log" >&2 || true
    exit 1
  fi
  if curl -fsS -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "\"$ADAPTER\""; then
    READY=1
    echo "vLLM ready after $((attempt * 5))s on port $PORT."
    break
  fi
  sleep 5
done

if [ "$READY" -ne 1 ]; then
  echo "ABORT: vLLM failed to become ready within 900s on port $PORT." >&2
  tail -n 30 "$PLAN_DIR/vllm_ft64_target.log" >&2 || true
  exit 1
fi

echo "=== [2/3] Running 4-study T=0 inference ($RUN_NAME) ==="
cd /home/cthou/NAS2/cthou/llme
OPENAI_API_KEY='' /home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd run \
  --run "$RUN_NAME" \
  --endpoint "http://127.0.0.1:${PORT}/v1" \
  --model "$ADAPTER" \
  --pids-file docs/twin500/2026-12-07-finetune/split_manifest.json \
  --concurrency 3

cleanup

echo "=== [3/3] Running CPU scoring ($RUN_NAME) ==="
OPENAI_API_KEY='' /home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd score \
  --run "$RUN_NAME" \
  --pids-file docs/twin500/2026-12-07-finetune/split_manifest.json

echo "=== Diagnostic A + 4-Study Inference & Scoring Completed ==="
