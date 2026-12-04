#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

unset RUNPOD_API_KEY

echo "=== SYSTEM DEPENDENCIES ==="

apt-get update

apt-get install -y --no-install-recommends \
  git \
  curl \
  python-is-python3 \
  sqlite3

echo "=== RUNTIME VERIFICATION ==="

python - <<'PY'
import sys
import torch
import vllm
import huggingface_hub

print("Python:", sys.version)
print("Python executable:", sys.executable)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("vLLM:", vllm.__version__)
print("HF Hub:", huggingface_hub.__version__)

assert sys.version_info[:3] == (3, 12, 3)
assert vllm.__version__ == "0.33.0"
assert torch.__version__ == "2.14.0+cu130"
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
assert "A100" in torch.cuda.get_device_name(0)

print("RUNTIME_VERIFIED")
PY

echo "=== CLI COMPATIBILITY ==="

vllm serve --help=all > /tmp/serve-help.txt 2>&1

for FLAG in \
  disable-prefix-caching \
  max-num-batched-tokens \
  max-num-seqs
do
  grep -q -- "--$FLAG" /tmp/serve-help.txt
done

vllm bench serve --help=all > /tmp/bench-help.txt 2>&1

for FLAG in goodput tokenizer save-detailed
do
  grep -q -- "--$FLAG" /tmp/bench-help.txt
done

echo "CLI_COMPATIBILITY_OK"

echo "=== PROMETHEUS ==="

bash runpod/install_prometheus_article2.sh

export PATH="$HOME/.local/bin:$PATH"

promtool check config runpod/prometheus-article2.yml

echo "=== FINAL PREFLIGHT ==="

bash runpod/preflight_article2.sh

echo "ARTICLE2_BOOTSTRAP_OK"
