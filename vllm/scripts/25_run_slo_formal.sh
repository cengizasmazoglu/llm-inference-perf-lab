#!/usr/bin/env bash
set -euo pipefail

MODEL="Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION="aa8e72537993ba99e69dfaafa59ed015b17504d1"

PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-}"
MAX_MODEL_LEN=8192

INPUT_LEN=512
OUTPUT_LEN=128
NUM_PROMPTS=2048
SEED=101

SLO_TTFT_MS=500
SLO_TPOT_MS=25

REQUEST_RATES="32 34 36"

EXPERIMENT_ID="024_slo_formal_$(date -u +%Y%m%dT%H%M%SZ)"
EXPERIMENT_DIR="$PWD/vllm/results/raw/$EXPERIMENT_ID"

SERVER_PID=""
TELEMETRY_PID=""
PROM_PID=""


if [[ -n "$(git status --porcelain)" ]]; then
    echo "ERROR: Formal experiments require a clean Git worktree."
    exit 1
fi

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


stop_prometheus() {
    if [[ -n "$PROM_PID" ]]; then
        kill -TERM "$PROM_PID" 2>/dev/null || true
        wait "$PROM_PID" 2>/dev/null || true
        PROM_PID=""
    fi
}

start_prometheus() {
    command -v prometheus >/dev/null
    command -v promtool >/dev/null

    PROM_PORT="${PROM_PORT:-19090}"

    if curl -s --max-time 2         "http://127.0.0.1:$PROM_PORT/" >/dev/null; then
        echo "ERROR: Prometheus port already occupied."
        exit 1
    fi

    sed "s/127.0.0.1:8000/127.0.0.1:$PORT/"         runpod/prometheus-article2.yml         > "$EXPERIMENT_DIR/prometheus.yml"

    prometheus --version         > "$EXPERIMENT_DIR/prometheus-version.txt" 2>&1

    promtool check config         "$EXPERIMENT_DIR/prometheus.yml"

    prometheus         --config.file="$EXPERIMENT_DIR/prometheus.yml"         --storage.tsdb.path="$EXPERIMENT_DIR/prometheus-data"         --web.listen-address="127.0.0.1:$PROM_PORT"         > "$EXPERIMENT_DIR/prometheus.log" 2>&1 &

    PROM_PID=$!

    for _ in $(seq 1 30); do
        if curl -fsS --max-time 2             "http://127.0.0.1:$PROM_PORT/-/ready"             >/dev/null 2>&1; then
            echo "PROMETHEUS_READY"
            return 0
        fi

        kill -0 "$PROM_PID" || return 1
        sleep 1
    done

    echo "ERROR: Prometheus readiness timeout."
    return 1
}

cleanup() {
  stop_telemetry
  stop_server
  stop_prometheus
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "=== Article 2: Formal SLO Validation ==="
echo "EXPERIMENT_ID=$EXPERIMENT_ID"

if curl -fsS --max-time 2 \
    "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "ERROR: A server is already running on port $PORT"
  exit 1
fi

cat > "$EXPERIMENT_DIR/experiment-config.txt" <<EOF
experiment=slo_formal
formal_evidence=true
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
seeds=101 202 303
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

  local CONFIG_DIR="$EXPERIMENT_DIR/rep_${SEED}/$NAME"

  mkdir -p "$CONFIG_DIR"

  echo "=== Starting configuration: $NAME ==="

  RUN_ID="${EXPERIMENT_ID}_s${SEED}_${NAME}" \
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
  HOST=127.0.0.1 \
  VLLM_SERVER_DEV_MODE=1 \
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


  echo "=== Capturing effective scheduler configuration ==="

  CONFIG_ARGS=()

  if [[ -n "$TOKENS" ]]; then
    CONFIG_ARGS+=(--tokens "$TOKENS")
  fi

  if [[ -n "$SEQS" ]]; then
    CONFIG_ARGS+=(--seqs "$SEQS")
  fi

  python vllm/scripts/29_capture_server_config.py \
    "$CONFIG_DIR/effective-server-config.json" \
    --port "$PORT" \
    "${CONFIG_ARGS[@]}"

  echo "=== Warmup: $NAME ==="


  RUN_ID="${EXPERIMENT_ID}_s${SEED}_${NAME}_warmup" \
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

    date +%s.%N > "$POINT_DIR/benchmark-wrapper-start.txt"

    RUN_ID="${EXPERIMENT_ID}_s${SEED}_${NAME}_r${RATE}" \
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

    date +%s.%N > "$POINT_DIR/benchmark-wrapper-end.txt"

    stop_telemetry

    curl -fsS --max-time 10 \
      "http://127.0.0.1:$PORT/metrics" \
      > "$POINT_DIR/metrics-after.prom"

    python \
      vllm/scripts/30_extract_request_gpu_window.py \
      "$POINT_DIR"

    sleep 2

    python vllm/scripts/28_validate_prometheus.py \
      "$POINT_DIR" --port "$PROM_PORT"

  done

  stop_server
}


start_prometheus

for SEED in 101 202 303; do

    case "$SEED" in
        101)
            REQUEST_RATES="32 34 36"
            run_config "default" "" ""
            run_config "b8192_s96" "8192" "96"
            ;;
        202)
            REQUEST_RATES="36 32 34"
            run_config "b8192_s96" "8192" "96"
            run_config "default" "" ""
            ;;
        303)
            REQUEST_RATES="34 36 32"
            run_config "default" "" ""
            run_config "b8192_s96" "8192" "96"
            ;;
    esac

done

stop_prometheus


echo "=== Validating pilot artifacts ==="

EXPECTED=18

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

echo "=== FORMAL SLO EXPERIMENT COMPLETE ==="
echo "$EXPERIMENT_DIR"
