#!/usr/bin/env bash
set -euo pipefail

VERSION="0.8.1"
ENV_DIR="${GUIDELLM_ENV:-$HOME/.venvs/guidellm-article2}"

python -m venv "$ENV_DIR"

"$ENV_DIR/bin/python" -m pip install uv

"$ENV_DIR/bin/uv" pip install \
    --python "$ENV_DIR/bin/python" \
    --torch-backend cpu \
    "guidellm[recommended]==$VERSION"

"$ENV_DIR/bin/python" -m pip check

"$ENV_DIR/bin/python" - <<'PY'
from importlib.metadata import version

assert version("guidellm") == "0.8.1"
print("GuideLLM:", version("guidellm"))
PY

"$ENV_DIR/bin/guidellm" --help
"$ENV_DIR/bin/guidellm" run --help

echo "GUIDELLM_INSTALL_OK"
