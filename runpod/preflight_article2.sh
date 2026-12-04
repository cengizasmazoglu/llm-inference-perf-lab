#!/usr/bin/env bash
set -euo pipefail

echo "=== Mandatory runtime ==="

python - <<'PY'
import torch
import vllm

print("vLLM:", vllm.__version__)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)

assert torch.cuda.is_available(), "CUDA unavailable"

print("GPU:", torch.cuda.get_device_name(0))
print("BF16 supported:", torch.cuda.is_bf16_supported())
PY

nvidia-smi
git --version
curl --version | head -1

echo "=== Storage ==="
df -h / /workspace

echo "=== Optional tools ==="

for TOOL in nsys sqlite3 prometheus guidellm; do
  if command -v "$TOOL" >/dev/null 2>&1; then
    echo "$TOOL: AVAILABLE"
  else
    echo "$TOOL: NOT INSTALLED"
  fi
done

echo "PREFLIGHT_OK"
