#!/usr/bin/env bash
set -euo pipefail

VERSION="2026.6.1.251-266139333969v0"

URL="https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/NsightSystems-linux-cli-public-2026.6.1.251-39333969.deb"

if command -v nsys >/dev/null 2>&1; then
    nsys --version | grep -F "$VERSION"
    echo "NSIGHT_INSTALL_OK"
    exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fL --retry 2 "$URL" \
    -o "$TMP/nsight-cli.deb"

test "$(dpkg-deb -f "$TMP/nsight-cli.deb" Version)" \
    = "$VERSION"

test "$(dpkg-deb -f "$TMP/nsight-cli.deb" Architecture)" \
    = "amd64"

sha256sum "$TMP/nsight-cli.deb"

apt-get install -y --no-install-recommends \
    "$TMP/nsight-cli.deb"

nsys --version | grep -F "$VERSION"

echo "NSIGHT_INSTALL_OK"
