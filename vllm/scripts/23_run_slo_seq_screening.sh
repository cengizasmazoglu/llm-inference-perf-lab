#!/usr/bin/env bash
set -euo pipefail

MODEL="Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION="aa8e72537993ba99e69dfaafa59ed015b17504d1"

PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-}"
MAX_MODEL_LEN=8192

INPUT_LEN=512
OUTPUT_LEN=128
NUM_PROMPTS="${NUM_PROMPTS:-512}"
SEED=0

SLO_TTFT_MS=500
SLO_TPOT_MS=25

REQUEST_RATES="${REQUEST_RATES:-34 36}"

EXPERIMENT_ID="023_slo_seq_screening_$(date -u +%Y%m%dT%H%M%SZ)"
EXPERIMENT_DIR="$PWD/vllm/results/raw/$EXPERIMENT_ID"

SERVER_PID=""
TELEMETRY_PID=""

mkdir -p "$EXPERIMENT_DIR"

stop_telemetry() {
  if [[ -n "$TELEMETRY_PID" ]]; then
    kill "$TELEMETRY_PID" 2>/dev/null || true
    wait "$TELEMETRY_PID" 2>/dev/null || true
    TELEMETRY_PID=""
  fi
}

stop_server() {
  if [[ -n "$SERVER_PID" ]]; then
    kill -- "-$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}

cleanup() {
  stop_telemetry
  stop_server
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== Article 2: SLO Pilot ==="
echo "EXPERIMENT_ID=$EXPERIMENT_ID"

if curl -fsS --max-time 2 \
    "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "ERROR: A server is already running on port $PORT"
  exit 1
fi

cat > "$EXPERIMENT_DIR/experiment-config.txt" <<EOF
experiment=slo_seq_screening
formal_evidence=false
model=$MODEL
model_revision=$MODEL_REVISION
gpu_memory_utilization=${GPU_UTIL:-default}
max_model_len=$MAX_MODEL_LEN
prefix_caching=off
input_len=$INPUT_LEN
output_len=$OUTPUT_LEN
num_prompts=$NUM_PROMPTS
request_rates=$REQUEST_RATES
burstiness=1.0
seed=$SEED
primary_ttft_ms=500
primary_tpot_ms=25
secondary_ttft_ms=1000
secondary_tpot_ms=50
required_attainment=0.95
EOF

git rev-parse HEAD > "$EXPERIMENT_DIR/git-commit.txt"
git diff > "$EXPERIMENT_DIR/runtime.patch"
cp "$0" "$EXPERIMENT_DIR/experiment-runner.sh"


RUN_ID="$EXPERIMENT_ID" \
RUN_DIR="$EXPERIMENT_DIR" \
bash vllm/scripts/00_check_env.sh

echo "=== Capturing runtime CLI ==="

vllm bench serve --help=all \
  > "$EXPERIMENT_DIR/benchmark-help.txt" 2>&1

grep -q -- '--goodput' "$EXPERIMENT_DIR/benchmark-help.txt"
grep -q -- '--tokenizer' "$EXPERIMENT_DIR/benchmark-help.txt"

echo "=== Downloading exact model revision ==="

BENCH_TOKENIZER="$(
python - <<'PY'
from huggingface_hub import snapshot_download

print(snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    revision="aa8e72537993ba99e69dfaafa59ed015b17504d1"
))
PY
)"

echo "$BENCH_TOKENIZER" \
  > "$EXPERIMENT_DIR/model-snapshot.txt"

run_config() {
  local NAME="$1"
  local TOKENS="$2"
  local SEQS="$3"

  local CONFIG_DIR="$EXPERIMENT_DIR/$NAME"

  mkdir -p "$CONFIG_DIR"

  echo "=== Starting configuration: $NAME ==="

  RUN_ID="${EXPERIMENT_ID}_${NAME}" \
  RUN_DIR="$CONFIG_DIR" \
  MODEL="$MODEL" \
  MODEL_REVISION="$MODEL_REVISION" \
  PORT="$PORT" \
  GPU_UTIL="$GPU_UTIL" \
  MAX_MODEL_LEN="$MAX_MODEL_LEN" \
  PREFIX_CACHING=off \
  PREFIX_CACHE_OFF_FLAG="${PREFIX_CACHE_OFF_FLAG:---disable-prefix-caching}" \
  MAX_NUM_BATCHED_TOKENS="$TOKENS" \
  MAX_NUM_SEQS="$SEQS" \
  setsid bash vllm/scripts/01_serve_baseline.sh &

  SERVER_PID=$!
  echo "$SERVER_PID" > "$CONFIG_DIR/server.pid"

  local READY=0

  for _ in $(seq 1 420); do
    if curl -fsS --max-time 2 \
        "http://127.0.0.1:$PORT/health" \
        >/dev/null 2>&1; then
      READY=1
      break
    fi

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "ERROR: Server exited."
      exit 1
    fi

    sleep 1
  done

  if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: Server readiness timeout."
    exit 1
  fi

  echo "=== Warmup: $NAME ==="

  RUN_ID="${EXPERIMENT_ID}_${NAME}_warmup" \
  RUN_DIR="$CONFIG_DIR/_warmup" \
  MODEL="$MODEL" \
  BENCH_TOKENIZER="$BENCH_TOKENIZER" \
  PORT="$PORT" \
  NUM_PROMPTS=64 \
  NUM_WARMUPS=0 \
  REQUEST_RATE=10 \
  BURSTINESS=1.0 \
  MAX_CONCURRENCY="" \
  INPUT_LEN="$INPUT_LEN" \
  OUTPUT_LEN="$OUTPUT_LEN" \
  SEED="$SEED" \
  SLO_TTFT_MS="" \
  SLO_TPOT_MS="" \
  bash vllm/scripts/02_bench_random_baseline.sh

  for RATE in $REQUEST_RATES; do
    local POINT_DIR="$CONFIG_DIR/rate_${RATE}"

    mkdir -p "$POINT_DIR"

    echo "=== $NAME / ${RATE} req/s ==="

    curl -fsS --max-time 10 \
      "http://127.0.0.1:$PORT/metrics" \
      > "$POINT_DIR/metrics-before.prom"

    RUN_DIR="$POINT_DIR" \
    SAMPLE_INTERVAL_S=0.5 \
    bash vllm/scripts/04_collect_gpu_metrics.sh &

    TELEMETRY_PID=$!

    sleep 0.25

    RUN_ID="${EXPERIMENT_ID}_${NAME}_r${RATE}" \
    RUN_DIR="$POINT_DIR" \
    MODEL="$MODEL" \
    BENCH_TOKENIZER="$BENCH_TOKENIZER" \
    PORT="$PORT" \
    NUM_PROMPTS="$NUM_PROMPTS" \
    NUM_WARMUPS=0 \
    REQUEST_RATE="$RATE" \
    BURSTINESS=1.0 \
    MAX_CONCURRENCY="" \
    INPUT_LEN="$INPUT_LEN" \
    OUTPUT_LEN="$OUTPUT_LEN" \
    SEED="$SEED" \
    SLO_TTFT_MS="$SLO_TTFT_MS" \
    SLO_TPOT_MS="$SLO_TPOT_MS" \
    bash vllm/scripts/02_bench_random_baseline.sh

    stop_telemetry

    curl -fsS --max-time 10 \
      "http://127.0.0.1:$PORT/metrics" \
      > "$POINT_DIR/metrics-after.prom"

    python \
      vllm/scripts/09_extract_benchmark_gpu_window.py \
      "$POINT_DIR"

    sleep 2
  done

  stop_server
}

run_config "default" "" ""
run_config "b8192_s64" "8192" "64"
run_config "b8192_s96" "8192" "96"

echo "=== Validating pilot artifacts ==="

EXPECTED=0
for RATE in $REQUEST_RATES; do
  EXPECTED=$((EXPECTED + 3))
done

ACTUAL="$(
  find "$EXPERIMENT_DIR" \
    -path '*/rate_*/benchmark.json' \
    -type f | wc -l
)"

echo "Expected benchmark files: $EXPECTED"
echo "Actual benchmark files:   $ACTUAL"

if [[ "$ACTUAL" -ne "$EXPECTED" ]]; then
  echo "ERROR: Incomplete experiment."
  exit 1
fi

bash vllm/scripts/07_pack_run.sh "$EXPERIMENT_DIR"

echo "=== SLO PILOT COMPLETE ==="
echo "$EXPERIMENT_DIR"
