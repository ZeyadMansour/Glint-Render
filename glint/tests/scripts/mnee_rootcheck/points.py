"""Floor points and light points for the MNEE root check.

One GPU pixel = one (floor point, light point) pair: pixel q = f * N_LIGHT + l. All coordinates
are f32 values, written into the WGSL as literals, so the GPU and the Python check use the same
points exactly.

Floor: the 4 points of the earlier check (docs/research/manifold-nee.md, validation table), then
an 8 × 8 grid over x, z in [-0.45, 0.45] (the floor around the sphere's contact point, where the
caustic is; the innermost points are about 0.006 from the sphere, so the visible arc is tiny).
Light: the 14 points of the earlier check, then uniform random points on the 0.3 × 0.3 light.
"""

import numpy as np

OLD_FLOOR = [(0.3, 0.1), (0.1, -0.05), (-0.25, 0.2), (0.35, -0.2)]
OLD_LIGHT = [
    (0.0375, 0.1192), (0.0827, -0.0824), (-0.06, 0.1121), (-0.1484, 0.0964),
    (0.0891, -0.0096), (-0.0591, -0.0665), (-0.0735, -0.0165), (0.0014, 0.016),
    (0.1487, 0.0878), (0.0367, 0.1467), (-0.0854, -0.1019), (0.0338, -0.1368),
    (-0.1393, 0.0045), (-0.0101, 0.1252),
]
WIDTH = 128
N_LIGHT = 240  # 68 floor points × 240 light points = 16 320 pairs <= 128²


def floor_points():
    g = [(-0.45 + 0.9 * (i + 0.5) / 8) for i in range(8)]
    pts = OLD_FLOOR + [(x, z) for z in g for x in g]
    return np.array(pts, dtype=np.float32)


def light_points(seed=20261203):
    rng = np.random.default_rng(seed)
    extra = rng.uniform(-0.15, 0.15, size=(N_LIGHT - len(OLD_LIGHT), 2))
    return np.vstack([np.array(OLD_LIGHT), extra]).astype(np.float32)


def wgsl_array(name, pts):
    body = ",\n    ".join(f"vec2<f32>({float(a)!r}, {float(b)!r})" for a, b in pts)
    return f"var<private> {name}: array<vec2<f32>, {len(pts)}> = array<vec2<f32>, {len(pts)}>(\n    {body},\n);\n"
