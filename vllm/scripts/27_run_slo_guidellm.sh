#!/usr/bin/env bash
set -euo pipefail

MODEL="Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION="aa8e72537993ba99e69dfaafa59ed015b17504d1"

PORT="${PORT:-8000}"
GUIDELLM_ENV="${GUIDELLM_ENV:-$HOME/.venvs/guidellm-article2}"
GUIDELLM="$GUIDELLM_ENV/bin/guidellm"

EXPERIMENT_ID="027_slo_guidellm_$(date -u +%Y%m%dT%H%M%SZ)"
EXPERIMENT_DIR="$PWD/vllm/results/raw/$EXPERIMENT_ID"

SERVER_PID=""

unset RUNPOD_API_KEY

test -x "$GUIDELLM"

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

git rev-parse HEAD > "$EXPERIMENT_DIR/git-commit.txt"

cp "$0" "$EXPERIMENT_DIR/experiment-runner.sh"

"$GUIDELLM_ENV/bin/python" -m pip freeze \
    > "$EXPERIMENT_DIR/guidellm-dependencies.txt"

"$GUIDELLM" run --help \
    > "$EXPERIMENT_DIR/guidellm-help.txt"

cat > "$EXPERIMENT_DIR/experiment-config.txt" <<CONFIG
experiment=slo_guidellm
purpose=independent_benchmark_validation
model=$MODEL
model_revision=$MODEL_REVISION
guidellm_version=0.8.1
prompt_tokens=512
output_tokens=128
arrival_distribution=poisson
request_rates=32 34 36
max_requests=1024
seed=404
primary_ttft_ms=500
primary_tpot_ms=25
CONFIG

BENCH_TOKENIZER="$(
python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    revision="aa8e72537993ba99e69dfaafa59ed015b17504d1"
))
PY
)"

run_config() {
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
    PROFILER=none \
    VLLM_SERVER_DEV_MODE=1 \
    setsid bash vllm/scripts/01_serve_baseline.sh &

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

    python vllm/scripts/29_capture_server_config.py \
        "$DIR/effective-server-config.json" \
        --port "$PORT"

    RUN_DIR="$DIR/warmup" \
    MODEL="$MODEL" \
    PORT="$PORT" \
    BENCH_TOKENIZER="$BENCH_TOKENIZER" \
    NUM_PROMPTS=64 \
    NUM_WARMUPS=0 \
    INPUT_LEN=512 \
    OUTPUT_LEN=128 \
    REQUEST_RATE=10 \
    SEED=404 \
    bash vllm/scripts/02_bench_random_baseline.sh

    BACKEND="$(
        python - "$PORT" "$MODEL" <<'PY'
import json
import sys

print(json.dumps({
    "kind": "openai_http",
    "target": f"http://127.0.0.1:{sys.argv[1]}",
    "model": sys.argv[2],
    "request_format": "/v1/chat/completions",
    "extras": {
        "body": {
            "temperature": 0,
            "ignore_eos": True
        }
    }
}))
PY
    )"

    for RATE in 32 34 36; do

        POINT="$DIR/rate_$RATE"

        mkdir -p "$POINT"

        echo "=== GUIDELLM: $NAME / $RATE RPS ==="

        CMD=(
            "$GUIDELLM" run
            --backend "$BACKEND"
            --tokenizer "kind=huggingface_auto,model=$BENCH_TOKENIZER"
            --data kind=synthetic_text,prompt_tokens=512,output_tokens=128
            --profile "kind=poisson,rate=$RATE"
            --constraint kind=max_requests,count=1024
            --seed kind=static,value=404
            --metrics '{"kind":"generative","slo":{"ttft_ms":500,"tpot_ms":25}}'
            --output "kind=json,path=$POINT/guidellm.json"
            --output "kind=csv,path=$POINT/guidellm.csv"
        )

        printf '%q ' "${CMD[@]}" \
            > "$POINT/benchmark-command.txt"

        printf '\n' >> "$POINT/benchmark-command.txt"

        timeout --kill-after=15s 240s \
            "${CMD[@]}" 2>&1 |
            tee "$POINT/guidellm.log"

        test -s "$POINT/guidellm.json"
        test -s "$POINT/guidellm.csv"

        python -m json.tool \
            "$POINT/guidellm.json" >/dev/null

        sleep 3
    done

    cleanup
}

run_config default "" ""
run_config b8192_s96 8192 96

ACTUAL="$(
    find "$EXPERIMENT_DIR" \
        -name guidellm.json -type f | wc -l
)"

test "$ACTUAL" -eq 6

bash vllm/scripts/07_pack_run.sh "$EXPERIMENT_DIR"

echo "GUIDELLM_EXPERIMENT_COMPLETE"
echo "$EXPERIMENT_DIR"
