#!/usr/bin/env python3
"""Mitsuba 3 spectral reference for Glint's `glass-prism` scene (prism dispersion test).

Same geometry as `glint_core::Scene::glass_prism`: a triangular prism along x (cross-section
in y–z, vertices (y, z) = (−1, −0.8), (1, −0.8), (0, 0.9), x in [−1.5, 1.5]) of BK7 glass
(constant index 1.5046: Mitsuba's named `bk7`
spectrum does not disperse in 3.9.1, so it is not a dispersion reference), in front of a backdrop
made of unit-height stripes, alternately white (emitting) and black. No environment. Renders in the
`scalar_spectral` variant and writes a linear-RGB PFM.

Usage: mitsuba_glass_prism.py OUT.pfm WIDTH HEIGHT SPP [WORKDIR]
Requires: pip install mitsuba numpy   (tested with Mitsuba 3.9.1)
"""
import os
import sys
import tempfile

import numpy as np

import mitsuba as mi

mi.set_variant("scalar_spectral")

TRI = np.array([[-1.0, -0.8], [1.0, -0.8], [0.0, 0.9]])  # (y, z)
X0, X1 = -1.5, 1.5


def prism_triangles():
    """Outward-oriented triangles of the closed prism (same faces as Glint)."""
    centre = np.array([TRI[:, 0].mean(), TRI[:, 1].mean()])
    faces = []
    for i in range(3):
        a, b = TRI[i], TRI[(i + 1) % 3]
        quad = [(X0, *a), (X1, *a), (X1, *b), (X0, *b)]
        faces.append([quad[0], quad[1], quad[2]])
        faces.append([quad[0], quad[2], quad[3]])
    for x in (X0, X1):
        faces.append([(x, *TRI[0]), (x, *TRI[1]), (x, *TRI[2])])
    out = []
    for f in faces:
        p = np.array(f, dtype=float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        c = p.mean(axis=0)
        # Outward: the face normal points away from the prism's centre (x = 0 and its (y, z) centre).
        radial = np.array([c[0], c[1] - centre[0], c[2] - centre[1]])
        if np.dot(n, radial) < 0.0:
            p = p[[0, 2, 1]]
        out.append(p)
    return out


def write_obj(path):
    verts, faces = [], []
    for tri in prism_triangles():
        base = len(verts) + 1
        verts.extend(tri)
        faces.append((base, base + 1, base + 2))
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")


def main():
    out, width, height, spp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    workdir = sys.argv[5] if len(sys.argv) > 5 else tempfile.mkdtemp()
    int_ior = 1.5046  # Mitsuba 3.9.1 does not disperse named spectra here (see M3 report)
    obj = os.path.join(workdir, "prism.obj")
    write_obj(obj)
    T = mi.ScalarTransform4f
    backdrop = {}
    for j in range(8):
        y0 = -4.0 + j
        radiance = 1.0 if j % 2 == 0 else 0.0
        stripe = {
            "type": "rectangle",
            "to_world": T.translate([0.0, y0 + 0.5, -3.0]) @ T.scale([10.0, 0.5, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.0, 0.0, 0.0]}},
        }
        if radiance > 0.0:
            stripe["emitter"] = {"type": "area", "radiance": {"type": "rgb", "value": [radiance] * 3}}
        backdrop[f"stripe{j}"] = stripe
    prism = {
        "type": "obj",
        "filename": obj,
        "face_normals": True,
        "bsdf": {"type": "dielectric", "int_ior": int_ior, "ext_ior": 1.0},
    }
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 17},
        "sensor": {
            "type": "perspective",
            "fov": 30.0,
            "fov_axis": "y",
            "to_world": T.look_at(origin=[0.0, 0.0, 5.0], target=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0]),
            "film": {"type": "hdrfilm", "width": width, "height": height, "rfilter": {"type": "box"}, "pixel_format": "rgb"},
            "sampler": {"type": "independent", "sample_count": spp},
        },
        "prism": prism,
        **backdrop,
    })
    img = mi.render(scene)
    mi.Bitmap(img).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False).write(out)
    print(f"{out}: {width}x{height} @ {spp} spp (Mitsuba spectral, prism)")


if __name__ == "__main__":
    main()
