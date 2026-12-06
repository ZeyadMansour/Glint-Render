#!/usr/bin/env bash
# Build the glint-web WASM module and generate JS bindings into web/src/pkg.
# Usage: scripts/build-web.sh [--release]
# Requires: rustup target wasm32-unknown-unknown, wasm-bindgen-cli matching
# the wasm-bindgen crate version (see Cargo.lock). Uses wasm-opt if present.
set -euo pipefail
cd "$(dirname "$0")/.."
PROFILE=dev; DIR=debug
if [[ "${1:-}" == "--release" ]]; then PROFILE=release-wasm; DIR=release-wasm; fi
cargo build -p glint-web --target wasm32-unknown-unknown --profile "$PROFILE"
wasm-bindgen --target web --out-dir web/src/pkg --out-name glint_web \
  "target/wasm32-unknown-unknown/$DIR/glint_web.wasm"
if [[ "$PROFILE" == release-wasm ]] && command -v wasm-opt >/dev/null; then
  wasm-opt -Os web/src/pkg/glint_web_bg.wasm -o web/src/pkg/glint_web_bg.wasm
fi
ls -l web/src/pkg/glint_web_bg.wasm
