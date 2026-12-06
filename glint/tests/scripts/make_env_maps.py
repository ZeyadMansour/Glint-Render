#!/usr/bin/env python3
"""Procedural HDR environment maps for the web app and tests (no third-party images).

Writes equirectangular Radiance .hdr files (flat RGBE scanlines) to web/public/env/:
  studio.hdr  - dark grey studio with a large key softbox, a fill softbox and a rim strip
  sunset.hdr  - warm low sun over a gradient sky and a dark ground
  overcast.hdr - soft, even daylight (bright zenith, grey ground)

Directions follow glint-core's envmap convention: u = phi / 2pi, v = theta / pi with theta
measured from +y, direction (sin t cos p, cos t, sin t sin p).

Usage: python3 tests/scripts/make_env_maps.py [out_dir]
"""
import math
import os
import struct
import sys

W, H = 512, 256


def to_rgbe(r, g, b):
    m = max(r, g, b)
    if m < 1e-32:
        return bytes((0, 0, 0, 0))
    e = math.frexp(m)[1]
    s = 256.0 / (2.0 ** e)
    return bytes((min(255, int(r * s)), min(255, int(g * s)), min(255, int(b * s)), e + 128))


def write_hdr(path, fn):
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {H} +X {W}\n".encode())
        for j in range(H):
            row = bytearray()
            for i in range(W):
                u, v = (i + 0.5) / W, (j + 0.5) / H
                p, t = 2 * math.pi * u, math.pi * v
                d = (math.sin(t) * math.cos(p), math.cos(t), math.sin(t) * math.sin(p))
                row += to_rgbe(*fn(d))
            f.write(row)


def soft_box(d, centre, half_w, half_h, radiance):
    """Rectangular light seen around direction `centre` (angular half sizes in radians)."""
    cx, cy, cz = centre
    n = math.sqrt(cx * cx + cy * cy + cz * cz)
    cx, cy, cz = cx / n, cy / n, cz / n
    dot = d[0] * cx + d[1] * cy + d[2] * cz
    if dot <= 0:
        return 0.0
    # Tangent frame: right = up x centre, up' = centre x right.
    rx, ry, rz = cz, 0.0, -cx
    rn = math.sqrt(rx * rx + rz * rz) or 1.0
    rx, rz = rx / rn, rz / rn
    ux, uy, uz = cy * rz - cz * ry, cz * rx - cx * rz, cx * ry - cy * rx
    a = math.atan2(d[0] * rx + d[1] * ry + d[2] * rz, dot)
    b = math.atan2(d[0] * ux + d[1] * uy + d[2] * uz, dot)
    return radiance if abs(a) < half_w and abs(b) < half_h else 0.0


def studio(d):
    base = 0.04 + 0.03 * max(d[1], 0.0)
    key = soft_box(d, (0.6, 0.55, 0.6), 0.35, 0.25, 12.0)
    fill = soft_box(d, (-0.8, 0.25, 0.3), 0.3, 0.3, 3.0)
    rim = soft_box(d, (-0.2, 0.4, -0.9), 0.6, 0.06, 8.0)
    s = base + key + fill + rim
    return (s, s, s * 1.02)


def sunset(d):
    y = d[1]
    sun_dir = (0.8, 0.08, 0.2)
    n = math.sqrt(sum(c * c for c in sun_dir))
    cos_sun = sum(a * b / n for a, b in zip(d, sun_dir))
    if y < 0:
        g = 0.03
        return (g * 1.2, g, g * 0.8)
    t = 1.0 - y
    sky = (0.3 + 1.1 * t ** 3, 0.28 + 0.45 * t ** 3, 0.42 - 0.2 * t)
    glow = max(cos_sun, 0.0) ** 16 * 4.0
    disc = 90.0 if cos_sun > math.cos(math.radians(2.5)) else 0.0
    return (sky[0] + glow * 1.0 + disc, sky[1] + glow * 0.55 + disc * 0.7, sky[2] + glow * 0.25 + disc * 0.4)


def overcast(d):
    y = d[1]
    if y < 0:
        return (0.12, 0.12, 0.11)
    s = 0.6 + 0.9 * y
    return (s, s, s * 1.05)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "web", "public", "env")
    os.makedirs(out, exist_ok=True)
    for name, fn in (("studio", studio), ("sunset", sunset), ("overcast", overcast)):
        path = os.path.join(out, f"{name}.hdr")
        write_hdr(path, fn)
        print(f"wrote {path} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
