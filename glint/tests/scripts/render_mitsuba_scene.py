#!/usr/bin/env python3
"""Render a directory written by `glint export-mitsuba` with Mitsuba 3 (reference).

Usage: render_mitsuba_scene.py EXPORT_DIR OUT.pfm SPP [--max-depth N]

The export holds OBJ files (per-corner normals and UVs), base-colour PNGs and a
scene.json with the camera, the constant environment and each material's base
colour. Materials are Lambertian (`--diffuse-only` on the Glint side), so the two
renderers share the same light transport model; Glint's textures are sampled with
mip maps and Mitsuba's bilinearly, which can differ slightly at distance.

Requires: pip install mitsuba numpy   (tested with Mitsuba 3.9.1)
"""
import json
import os
import sys

import numpy as np


def write_pfm(path, img):
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode())
        f.write(np.ascontiguousarray(img[::-1], dtype="<f4").tobytes())


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    export_dir, out, spp = sys.argv[1], sys.argv[2], int(sys.argv[3])
    max_depth = int(sys.argv[sys.argv.index("--max-depth") + 1]) if "--max-depth" in sys.argv else 33
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    sc = json.load(open(os.path.join(export_dir, "scene.json")))
    cam = sc["camera"]
    shapes = {}
    for m in sc["materials"]:
        if m["base_texture"]:
            # The material factor is already folded into this PNG (linear-light scaling).
            tex = {
                "type": "bitmap",
                "filename": os.path.join(export_dir, m["base_texture"]),
                "filter_type": "bilinear",
                "raw": False,
            }
        else:
            tex = {"type": "rgb", "value": m["albedo"]}
        if m.get("metallic", 0.0) > 0.0:
            # Metal: Mitsuba's principled BSDF (GGX, alpha = roughness^2, base colour as F0),
            # matching Glint's metallic path. The roughness and metallic factors are constant.
            material = {
                "type": "principled",
                "base_color": tex,
                "roughness": m["roughness"],
                "metallic": m["metallic"],
                "specular": m.get("specular", 0.5),
            }
        else:
            material = {"type": "diffuse", "reflectance": tex}
        shapes[f"m{m['index']}"] = {
            "type": "obj",
            "filename": os.path.join(export_dir, m["obj"]),
            "face_normals": False,
            "bsdf": {
                "type": "twosided",
                "material": material,
            },
        }
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "path", "max_depth": max_depth},
            "sensor": {
                "type": "perspective",
                "fov": cam["vfov_deg"],
                "fov_axis": "y",
                "to_world": mi.ScalarTransform4f().look_at(
                    origin=cam["origin"], target=cam["target"], up=cam["up"]
                ),
                "film": {
                    "type": "hdrfilm",
                    "width": sc["width"],
                    "height": sc["height"],
                    "pixel_format": "rgb",
                    "component_format": "float32",
                    "rfilter": {"type": "box"},
                },
                "sampler": {"type": "independent", "sample_count": spp},
            },
            "env": {
                "type": "constant",
                "radiance": {"type": "rgb", "value": sc["environment"]},
            },
            **shapes,
        }
    )
    img = np.array(mi.render(scene, spp=spp))
    write_pfm(out, img)
    print(f"{out}: {sc['width']}x{sc['height']} @ {spp} spp (Mitsuba), mean rgb {img.reshape(-1, 3).mean(0)}")


if __name__ == "__main__":
    main()
