#!/usr/bin/env bash
set -euo pipefail

MODEL="Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION="aa8e72537993ba99e69dfaafa59ed015b17504d1"

PORT="${PORT:-8000}"
RATE=34
SEED=0

EXPERIMENT_ID="025_slo_nsys_$(date -u +%Y%m%dT%H%M%SZ)"
EXPERIMENT_DIR="$PWD/vllm/results/raw/$EXPERIMENT_ID"

SERVER_PID=""

unset RUNPOD_API_KEY

command -v nsys >/dev/null

if [[ -n "$(git status --porcelain)" ]]; then
    echo "ERROR: Git worktree must be clean"
    exit 1
fi

mkdir -p "$EXPERIMENT_DIR"

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

nsys --version > "$EXPERIMENT_DIR/nsys-version.txt"
nsys profile --help > "$EXPERIMENT_DIR/nsys-profile-help.txt"

git rev-parse HEAD > "$EXPERIMENT_DIR/git-commit.txt"

cp "$0" "$EXPERIMENT_DIR/experiment-runner.sh"

cat > "$EXPERIMENT_DIR/experiment-config.txt" <<CONFIG
experiment=slo_nsys
formal_evidence=false
purpose=bottleneck_attribution
model=$MODEL
model_revision=$MODEL_REVISION
request_rate=$RATE
num_prompts=512
input_len=512
output_len=128
seed=$SEED
CONFIG

echo "=== NSIGHT CUDA SMOKE TEST ==="

OUT_DIR="$EXPERIMENT_DIR/smoke" \
bash vllm/scripts/14_nsys_cuda_smoke.sh

BENCH_TOKENIZER="$(
python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    revision="aa8e72537993ba99e69dfaafa59ed015b17504d1"
))
PY
)"

run_profile() {

    local NAME="$1"
    local TOKENS="$2"
    local SEQS="$3"

    local DIR="$EXPERIMENT_DIR/$NAME"

    mkdir -p "$DIR"

    if curl -fsS --max-time 2 \
        "http://127.0.0.1:$PORT/health" \
        >/dev/null 2>&1; then
        echo "ERROR: Server already running"
        exit 1
    fi

    echo "=== PROFILING $NAME ==="

    RUN_ID="${EXPERIMENT_ID}_${NAME}" \
    RUN_DIR="$DIR" \
    MODEL="$MODEL" \
    MODEL_REVISION="$MODEL_REVISION" \
    HOST=127.0.0.1 \
    PORT="$PORT" \
    GPU_UTIL="" \
    MAX_MODEL_LEN=8192 \
    PREFIX_CACHING=off \
    PREFIX_CACHE_OFF_FLAG=--disable-prefix-caching \
    MAX_NUM_BATCHED_TOKENS="$TOKENS" \
    MAX_NUM_SEQS="$SEQS" \
    PROFILER=cuda \
    VLLM_SERVER_DEV_MODE=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    setsid nsys profile \
        --trace=cuda,nvtx \
        --sample=none \
        --cpuctxsw=none \
        --trace-fork-before-exec=true \
        --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop-shutdown \
        --kill=sigterm \
        --force-overwrite=true \
        --output="$DIR/profile" \
        bash vllm/scripts/01_serve_baseline.sh \
        > "$DIR/nsys-console.log" 2>&1 &

    SERVER_PID=$!

    READY=0

    for _ in $(seq 1 420); do
        if curl -fsS --max-time 2 \
            "http://127.0.0.1:$PORT/health" \
            >/dev/null 2>&1; then
            READY=1
            break
        fi

        kill -0 "$SERVER_PID"
        sleep 1
    done

    test "$READY" = 1

    echo "=== WARMUP ==="

    RUN_DIR="$DIR/warmup" \
    MODEL="$MODEL" \
    PORT="$PORT" \
    BENCH_TOKENIZER="$BENCH_TOKENIZER" \
    NUM_PROMPTS=64 \
    NUM_WARMUPS=0 \
    INPUT_LEN=512 \
    OUTPUT_LEN=128 \
    REQUEST_RATE=10 \
    SEED="$SEED" \
    bash vllm/scripts/02_bench_random_baseline.sh

    echo "=== STARTING CUDA CAPTURE ==="

    curl -fsS --max-time 60 -X POST \
        "http://127.0.0.1:$PORT/start_profile"

    date +%s.%N > "$DIR/profile-start.txt"

    RUN_DIR="$DIR/benchmark" \
    MODEL="$MODEL" \
    PORT="$PORT" \
    BENCH_TOKENIZER="$BENCH_TOKENIZER" \
    NUM_PROMPTS=512 \
    NUM_WARMUPS=0 \
    INPUT_LEN=512 \
    OUTPUT_LEN=128 \
    REQUEST_RATE="$RATE" \
    SEED="$SEED" \
    BURSTINESS=1.0 \
    MAX_CONCURRENCY="" \
    SLO_TTFT_MS=500 \
    SLO_TPOT_MS=25 \
    bash vllm/scripts/02_bench_random_baseline.sh

    date +%s.%N > "$DIR/profile-end.txt"

    echo "=== STOPPING CUDA CAPTURE ==="

    curl -fsS --max-time 120 -X POST \
        "http://127.0.0.1:$PORT/stop_profile" ||
        echo "Stop endpoint disconnected; validating report"

    echo "=== WAITING FOR REPORT FINALIZATION ==="

    for _ in $(seq 1 180); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            break
        fi
        sleep 1
    done

    if kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Nsight finalization timeout"
        exit 1
    fi

    wait "$SERVER_PID"
    SERVER_PID=""

    REPORT="$DIR/profile.nsys-rep"

    test -s "$REPORT"

    echo "=== VALIDATING CUDA KERNEL DATA ==="

    nsys stats \
        --report cuda_gpu_kern_sum \
        "$REPORT" > "$DIR/kernel-summary.txt"

    grep -q "CUDA GPU Kernel Summary" \
        "$DIR/kernel-summary.txt"

    grep -Eq '^[[:space:]]*[0-9]+(\.[0-9]+)?[[:space:]]+[0-9,]+' \
        "$DIR/kernel-summary.txt"

    nsys stats \
        --report cuda_api_sum \
        "$REPORT" > "$DIR/cuda-api-summary.txt"

    echo "PROFILE_VALIDATED: $NAME"

    ls -lh "$REPORT"

    sleep 3
}

run_profile default "" ""
run_profile b8192_s96 8192 96

bash vllm/scripts/07_pack_run.sh "$EXPERIMENT_DIR"

echo "NSIGHT_EXPERIMENT_COMPLETE"
echo "$EXPERIMENT_DIR"
