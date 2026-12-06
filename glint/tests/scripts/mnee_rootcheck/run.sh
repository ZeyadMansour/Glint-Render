#!/bin/bash
# MNEE root check: patch the kernel into a root-count probe, render one sample, restore the
# kernel, then compare against the Python replica and the dense f64 ground truth.
# Run from anywhere; needs a GPU adapter (the software adapter works). Usage: run.sh [OUT_DIR]
# MNEE_JAC_MAX=1.0 run.sh checks with that cut-off instead of the shipped one (the shader constant
# is edited and restored).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${1:-$ROOT/target/mnee_rootcheck}
K=crates/glint-shaders/wgsl/kernels/pathtrace.wgsl
M=crates/glint-shaders/wgsl/common/mnee.wgsl
CUT=${MNEE_JAC_MAX:-}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$ROOT"
git diff --quiet -- "$K" "$M" || { echo "refusing: $K or $M has local changes"; exit 1; }
trap 'git checkout -- "$K" "$M"' EXIT
SHIPPED=$(sed -n 's/^const MNEE_JAC_MAX: f32 = \([0-9.]*\);/\1/p' "$M")
[ -n "$SHIPPED" ] || { echo "MNEE_JAC_MAX not found in $M"; exit 1; }
CUT=${CUT:-$SHIPPED}
export MNEE_JAC_MAX=$CUT
sed -i "s/^const MNEE_JAC_MAX: f32 = $SHIPPED;/const MNEE_JAC_MAX: f32 = $CUT;/" "$M"
(cd "$HERE" && python3 patch_shader.py)
GLINT_DUMP="$OUT/dump.f32" cargo test -q --release -p glint-gpu --test caustic caustic_dump -- --ignored --nocapture
git checkout -- "$K" "$M"
echo "cut-off MNEE_JAC_MAX = $CUT"
(cd "$HERE" && python3 compare.py "$OUT/dump.f32" "$OUT/rows.json")
