#!/usr/bin/env python3
"""Directional albedo E(μ) of GGX (Mitsuba 3 roughconductor, Fresnel disabled)
for cross-checking glint-core's BSDF (M2).

A horizontal plane under a uniform environment of radiance 1, seen from directly
above: the pixel value equals E(μ=1) for the given alpha.

Usage: ggx_albedo_mitsuba.py ALPHA [SPP]
"""
import sys
import mitsuba as mi

mi.set_variant("scalar_rgb")
alpha = float(sys.argv[1])
spp = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
scene = mi.load_dict({
    "type": "scene",
    "integrator": {"type": "path", "max_depth": 2},
    "sensor": {
        "type": "perspective", "fov": 1.0,
        "to_world": mi.ScalarTransform4f().look_at(origin=[0, 5, 0], target=[0, 0, 0], up=[0, 0, 1]),
        "film": {"type": "hdrfilm", "width": 4, "height": 4, "rfilter": {"type": "box"}},
        "sampler": {"type": "independent", "sample_count": spp},
    },
    "env": {"type": "constant", "radiance": {"type": "rgb", "value": [1, 1, 1]}},
    "plane": {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f().rotate([1, 0, 0], -90).scale(50),
        "bsdf": {"type": "roughconductor", "alpha": alpha, "distribution": "ggx",
                 "material": "none", "specular_reflectance": 1.0},
    },
})
import numpy as np
img = np.array(mi.render(scene, spp=spp))
print(f"alpha {alpha}: E(mu=1) = {img[1, 1, 0]:.4f}")
