#!/usr/bin/env python3
"""Mitsuba 3 spectral reference for Glint's `glass-edge` scene (dispersion test).

Same geometry as `glint_core::Scene::glass_edge`: a coloured (0.8, 0.3, 0.2) and a grey
(0.5) backdrop half, a smooth dielectric sphere with constant index 1.5046 (Mitsuba's
named `bk7` spectrum does not disperse in 3.9.1, so this is not a dispersion reference) and a uniform environment of 1. Renders in the
`scalar_spectral` variant and writes a linear-RGB PFM.

Usage: mitsuba_glass_edge.py OUT.pfm WIDTH HEIGHT SPP
Requires: pip install mitsuba numpy   (tested with Mitsuba 3.9.1)
"""
import sys

import mitsuba as mi

mi.set_variant("scalar_spectral")


def main():
    out, width, height, spp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    int_ior = 1.5046  # Mitsuba 3.9.1 does not disperse named spectra here (see M3 report)
    T = mi.ScalarTransform4f
    backdrop_left = {
        "type": "rectangle",
        "to_world": T.translate([-5.0, 0.0, -3.0]) @ T.scale([5.0, 10.0, 1.0]),
        "bsdf": {"type": "twosided", "material": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.8, 0.3, 0.2]}}},
    }
    backdrop_right = {
        "type": "rectangle",
        "to_world": T.translate([5.0, 0.0, -3.0]) @ T.scale([5.0, 10.0, 1.0]),
        "bsdf": {"type": "twosided", "material": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}},
    }
    sphere = {
        "type": "sphere",
        "center": [0.0, 0.0, 0.0],
        "radius": 1.0,
        "bsdf": {"type": "dielectric", "int_ior": int_ior, "ext_ior": 1.0},
    }
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 17},
        "env": {"type": "constant", "radiance": {"type": "rgb", "value": [1.0, 1.0, 1.0]}},
        "sensor": {
            "type": "perspective",
            "fov": 30.0,
            "fov_axis": "y",
            "to_world": T.look_at(origin=[0.0, 0.0, 5.0], target=[0.0, 0.0, 0.0], up=[0.0, 1.0, 0.0]),
            "film": {"type": "hdrfilm", "width": width, "height": height, "rfilter": {"type": "box"}, "pixel_format": "rgb"},
            "sampler": {"type": "independent", "sample_count": spp},
        },
        "backdrop_left": backdrop_left,
        "backdrop_right": backdrop_right,
        "sphere": sphere,
    })
    img = mi.render(scene)
    mi.Bitmap(img).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False).write(out)
    print(f"{out}: {width}x{height} @ {spp} spp (Mitsuba spectral)")


if __name__ == "__main__":
    main()
