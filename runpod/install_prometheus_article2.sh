#!/usr/bin/env bash
set -euo pipefail

VERSION="3.13.6"
SHA256="19b5624e7a7af7459131b8187264e2bc9a00babc5400b556c73134307985e7af"

NAME="prometheus-${VERSION}.linux-amd64"
ARCHIVE="${NAME}.tar.gz"

PREFIX="${PROM_INSTALL_DIR:-$HOME/.local/bin}"

test "$(uname -m)" = "x86_64"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cd "$TMP"

curl -fL --retry 3 \
  "https://github.com/prometheus/prometheus/releases/download/v${VERSION}/${ARCHIVE}" \
  -o "$ARCHIVE"

echo "$SHA256  $ARCHIVE" | sha256sum -c -

tar -xzf "$ARCHIVE"

mkdir -p "$PREFIX"

install -m 755 "$NAME/prometheus" "$PREFIX/prometheus"
install -m 755 "$NAME/promtool" "$PREFIX/promtool"

"$PREFIX/prometheus" --version
"$PREFIX/promtool" --version

echo "PROMETHEUS_INSTALL_OK"
