#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL-0.50}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MODEL_REVISION="${MODEL_REVISION:-}"

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"

PREFIX_CACHING="${PREFIX_CACHING:-default}"

# none = normal serving
# cuda = expose vLLM CUDA profiling controls for Nsight Systems
PROFILER="${PROFILER:-none}"

RUN_ID="${RUN_ID:-001_vllm_baseline_$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="${RUN_DIR:-vllm/results/raw/$RUN_ID}"

mkdir -p "$RUN_DIR"

case "$PREFIX_CACHING" in
  default|on|off)
    ;;
  *)
    echo "PREFIX_CACHING must be: default, on, or off"
    exit 1
    ;;
esac

case "$PROFILER" in
  none|cuda)
    ;;
  *)
    echo "PROFILER must be: none or cuda"
    exit 1
    ;;
esac

CMD=(
  vllm serve "$MODEL"
  --host "${HOST:-0.0.0.0}"
  --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --generation-config vllm
)

if [[ -n "$GPU_UTIL" ]]; then
  CMD+=(--gpu-memory-utilization "$GPU_UTIL")
fi

if [[ -n "$MAX_NUM_BATCHED_TOKENS" ]]; then
  CMD+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

if [[ -n "$MAX_NUM_SEQS" ]]; then
  CMD+=(--max-num-seqs "$MAX_NUM_SEQS")
fi

if [[ -n "$MODEL_REVISION" ]]; then
  CMD+=(--revision "$MODEL_REVISION")
fi

case "$PREFIX_CACHING" in
  on)
    CMD+=(--enable-prefix-caching)
    ;;
  off)
    CMD+=("${PREFIX_CACHE_OFF_FLAG:---no-enable-prefix-caching}")
    ;;
esac

if [[ "$PROFILER" == "cuda" ]]; then
  CMD+=(--profiler-config.profiler cuda)
fi

# Optional explicit flags for experiments using this launcher.
CMD+=("$@")

cat > "$RUN_DIR/server-config.txt" <<EOF
model=$MODEL
model_revision=$MODEL_REVISION
port=$PORT
gpu_memory_utilization=${GPU_UTIL:-default}
max_model_len=$MAX_MODEL_LEN
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-default}
max_num_seqs=${MAX_NUM_SEQS:-default}
generation_config=vllm
prefix_caching=$PREFIX_CACHING
profiler=$PROFILER
EOF

printf '%q ' "${CMD[@]}" > "$RUN_DIR/server-command.txt"
printf '\n' >> "$RUN_DIR/server-command.txt"

echo "========================================"
echo "Starting vLLM server"
echo "========================================"
echo "MODEL=$MODEL"
echo "MODEL_REVISION=$MODEL_REVISION"
echo "PORT=$PORT"
echo "GPU_UTIL=$GPU_UTIL"
echo "MAX_MODEL_LEN=$MAX_MODEL_LEN"
echo "PREFIX_CACHING=$PREFIX_CACHING"
echo "PROFILER=$PROFILER"
echo "RUN_DIR=$RUN_DIR"
echo

"${CMD[@]}" 2>&1 | tee "$RUN_DIR/server.log"