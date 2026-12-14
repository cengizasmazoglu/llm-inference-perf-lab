#!/usr/bin/env bash
set -euo pipefail

test "$(uname -m)" = x86_64
if ! command -v curl >/dev/null; then
  apt-get update
  apt-get install -y --no-install-recommends curl ca-certificates
fi
command -v git
command -v python
command -v nvidia-smi
command -v vllm

if ! command -v prometheus >/dev/null || ! command -v promtool >/dev/null; then
  bash runpod/install_prometheus_article2.sh
fi
export PATH="$PATH:$PROM_INSTALL_DIR"
prometheus --version | head -n 1
vllm --version
