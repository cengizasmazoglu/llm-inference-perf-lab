#!/usr/bin/env bash
set -euo pipefail

if command -v nsys >/dev/null 2>&1; then
    echo "Using existing Nsight Systems installation"
else
    apt-get update

    VERSION="$(
        apt-cache policy nsight-systems-cli |
        awk '/Candidate:/ {print $2}'
    )"

    if [[ -z "$VERSION" || "$VERSION" == "(none)" ]]; then
        echo "ERROR: Nsight CLI package unavailable"
        exit 1
    fi

    apt-get install -y --no-install-recommends \
        "nsight-systems-cli=$VERSION"
fi

nsys --version
nsys status --environment

echo "NSIGHT_INSTALL_OK"
