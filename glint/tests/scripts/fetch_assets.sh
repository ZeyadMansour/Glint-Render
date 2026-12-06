#!/usr/bin/env bash
# Download the glTF sample assets used by the optional integration tests into
# tests/assets/ (git-ignored). Assets are from KhronosGroup/glTF-Sample-Assets:
#   Damaged Helmet (CC-BY 4.0, theblueturtle_) and Sponza (CC-BY 4.0 / CC0 textures,
#   Crytek/Frank Meinl), see each folder's LICENSE.md upstream.
set -euo pipefail
# tests/assets/ is git-ignored, so a fresh checkout does not have it: create it first.
mkdir -p "$(dirname "$0")/../assets"
ROOT="$(cd "$(dirname "$0")/../assets" && pwd)"
BASE=https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models
cd "$ROOT"
curl -fL -o DamagedHelmet.glb "$BASE/DamagedHelmet/glTF-Binary/DamagedHelmet.glb"
echo "fetched $ROOT/DamagedHelmet.glb"

SPONZA="$BASE/Sponza/glTF"
mkdir -p Sponza
curl -fL -o Sponza/Sponza.gltf "$SPONZA/Sponza.gltf"
curl -fL -o Sponza/Sponza.bin "$SPONZA/Sponza.bin"
# Every image the glTF references (names are taken from the file itself).
python3 - "$SPONZA" <<'PY'
import json, os, subprocess, sys
base = sys.argv[1]
doc = json.load(open("Sponza/Sponza.gltf"))
for img in doc.get("images", []):
    out = os.path.join("Sponza", img["uri"])
    if not os.path.exists(out):
        subprocess.run(["curl", "-fL", "-o", out, f"{base}/{img['uri']}"], check=True)
print(f"fetched Sponza ({len(doc.get('images', []))} images)")
PY
