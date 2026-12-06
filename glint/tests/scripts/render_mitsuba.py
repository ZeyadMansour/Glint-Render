#!/usr/bin/env python3
"""Render a Glint scene JSON (from `glint scene-dump`) with Mitsuba 3 and write
a little-endian PFM, producing the reference images in tests/golden/.

Usage: render_mitsuba.py scene.json out.pfm SPP [--variant scalar_rgb]
Requires: pip install mitsuba numpy   (tested with Mitsuba 3.9.1)

Matching conventions (see docs/validation.md):
  * diffuse surfaces are two-sided (`twosided` BSDF), as in Glint;
  * area emitters radiate from the front side (geometric normal
    cross(v1-v0, v2-v0)), as in Glint;
  * a path with k scattering events needs max_depth = k + 1 in Mitsuba, so
    max_depth = max_bounces + 1;
  * pixel filter: box of width 1 (Glint jitters uniformly inside the pixel).
"""
import json, sys, tempfile, os
import numpy as np


def write_pfm(path, img):
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"PF\n{w} {h}\n-1.0\n".encode())
        f.write(np.ascontiguousarray(img[::-1], dtype="<f4").tobytes())


def main():
    scene_path, out_path, spp = sys.argv[1], sys.argv[2], int(sys.argv[3])
    variant = "scalar_rgb"
    if "--variant" in sys.argv:
        variant = sys.argv[sys.argv.index("--variant") + 1]
    import mitsuba as mi

    mi.set_variant(variant)
    sc = json.load(open(scene_path))
    tmp = tempfile.mkdtemp()

    d = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": sc["max_bounces"] + 1},
        "sensor": {
            "type": "perspective",
            "fov": sc["camera"]["vfov_deg"],
            "fov_axis": "y",
            "to_world": mi.ScalarTransform4f().look_at(
                origin=sc["camera"]["origin"],
                target=sc["camera"]["target"],
                up=sc["camera"]["up"],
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
    }
    env = sc["environment"]
    if max(env) > 0:
        d["env"] = {"type": "constant", "radiance": {"type": "rgb", "value": env}}

    def bsdf(m):
        return {
            "type": "twosided",
            "material": {"type": "diffuse", "reflectance": {"type": "rgb", "value": m["albedo"]}},
        }

    def with_emitter(shape, m):
        shape["bsdf"] = bsdf(m)
        if max(m["emission"]) > 0:
            shape["emitter"] = {"type": "area", "radiance": {"type": "rgb", "value": m["emission"]}}
        return shape

    # One OBJ per material (faceted: face_normals avoids vertex-normal smoothing).
    by_mat = {}
    for t in sc["triangles"]:
        by_mat.setdefault(t["material"], []).append(t["v"])
    for mi_idx, tris in by_mat.items():
        path = os.path.join(tmp, f"m{mi_idx}.obj")
        with open(path, "w") as f:
            for v in tris:
                for p in v:
                    f.write("v {:.9g} {:.9g} {:.9g}\n".format(*p))
            for k in range(len(tris)):
                f.write(f"f {3*k+1} {3*k+2} {3*k+3}\n")
        d[f"mesh{mi_idx}"] = with_emitter(
            {"type": "obj", "filename": path, "face_normals": True}, sc["materials"][mi_idx]
        )
    for k, s in enumerate(sc["spheres"]):
        d[f"sphere{k}"] = with_emitter(
            {"type": "sphere", "center": s["center"], "radius": s["radius"]},
            sc["materials"][s["material"]],
        )

    scene = mi.load_dict(d)
    img = np.array(mi.render(scene, spp=spp))
    assert img.shape == (sc["height"], sc["width"], 3), img.shape
    write_pfm(out_path, img)
    print(f"{out_path}: {sc['width']}x{sc['height']} @ {spp} spp ({variant}), mean rgb {img.reshape(-1,3).mean(0)}")


if __name__ == "__main__":
    main()
