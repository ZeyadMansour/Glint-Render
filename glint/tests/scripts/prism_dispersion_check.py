#!/usr/bin/env python3
"""Independent check of prism dispersion in Glint's `glass-prism` render.

Mitsuba 3.9.1 does not disperse its named `bk7` spectrum (its renders are identical to a
constant index), so it cannot serve as a dispersion reference. This script predicts, with
Snell's law through the same prism and the same Cauchy index as Glint, where each stripe
edge of the backdrop lands for each wavelength, and compares the blue-minus-red offset with
the edge positions measured in Glint's PFM.

Usage: prism_dispersion_check.py GLINT.pfm
"""
import math
import sys

import numpy as np

TRI = np.array([[-1.0, -0.8], [1.0, -0.8], [0.0, 0.9]])  # prism cross-section (y, z)
CAMERA_Z = 5.0
BACKDROP_Z = -3.0
HALF_FOV = math.radians(15.0)


def n_of(lam_nm):
    return 1.5046 + 0.0042 / ((lam_nm / 1000.0) ** 2)


def hit_edges(p, d):
    out = []
    for i in range(3):
        a, b = TRI[i], TRI[(i + 1) % 3]
        e = b - a
        m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
        if abs(np.linalg.det(m)) < 1e-12:
            continue
        t, s = np.linalg.solve(m, a - p)
        if t > 1e-9 and -1e-9 <= s <= 1 + 1e-9:
            out.append((t, a, e))
    return sorted(out, key=lambda r: r[0])


def outward(a, e):
    n = np.array([e[1], -e[0]])
    n /= np.linalg.norm(n)
    if np.dot(n, (a + e / 2) - TRI.mean(0)) < 0:
        n = -n
    return n


def refract(d, n, eta):
    cos_i = -np.dot(d, n)
    k = 1 - eta * eta * (1 - cos_i * cos_i)
    if k < 0:
        return None
    return eta * d + (eta * cos_i - math.sqrt(k)) * n


def backdrop_y(ty, lam):
    """Height on the backdrop reached by a camera ray with slope ty, through the prism."""
    p = np.array([0.0, CAMERA_Z])
    d = np.array([ty, -1.0])
    d /= np.linalg.norm(d)
    hits = hit_edges(p, d)
    if not hits:
        return None
    t, a, e = hits[0]
    q = p + t * d
    n = n_of(lam)
    d1 = refract(d, outward(a, e), 1.0 / n)
    if d1 is None:
        return None
    exits = [x for x in hit_edges(q + 1e-7 * d1, d1) if x[0] > 1e-6]
    if not exits:
        return None
    t2, a2, e2 = exits[0]
    q2 = q + 1e-7 * d1 + t2 * d1
    d2 = refract(d1, -outward(a2, e2), n)
    if d2 is None or d2[1] >= 0:
        return None
    s = (BACKDROP_Z - q2[1]) / d2[1]
    return q2[0] + s * d2[0]


def slope_for_edge(y_edge, lam):
    grid = np.linspace(-0.6, 0.6, 4001)
    vals = [backdrop_y(g, lam) for g in grid]
    for i in range(len(grid) - 1):
        if vals[i] is None or vals[i + 1] is None:
            continue
        if (vals[i] - y_edge) * (vals[i + 1] - y_edge) < 0:
            a, b = grid[i], grid[i + 1]
            for _ in range(60):
                m = (a + b) / 2
                vm = backdrop_y(m, lam)
                if vm is None:
                    break
                if (backdrop_y(a, lam) - y_edge) * (vm - y_edge) <= 0:
                    b = m
                else:
                    a = m
            return (a + b) / 2
    return None


def row_of(ty, height):
    return height / 2 - (ty / math.tan(HALF_FOV)) * height / 2


def read_pfm(path):
    with open(path, "rb") as f:
        f.readline()
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4" if scale < 0 else ">f4")
    return data[: w * h * 3].reshape(h, w, 3)


def measured_edge_row(img, ch, lo, hi, col):
    prof = img[lo:hi, col, ch]
    grad = np.abs(np.diff(prof))
    i = int(np.argmax(grad))
    a, b = max(0, i - 2), min(len(grad), i + 3)
    w = grad[a:b]
    return lo + (w * np.arange(a, b)).sum() / w.sum() + 0.5


def main():
    img = read_pfm(sys.argv[1])
    height = img.shape[0]
    blue, red = 450.0, 650.0  # wavelengths compared
    for y_edge, (lo, hi) in [(1.0, (88, 104)), (2.0, (70, 86))]:
        tb = slope_for_edge(y_edge, blue)
        tr = slope_for_edge(y_edge, red)
        if tb is None or tr is None:
            print(f"edge y={y_edge}: no refracted solution")
            continue
        pred = row_of(tb, height) - row_of(tr, height)
        meas = [measured_edge_row(img, 2, lo, hi, c) - measured_edge_row(img, 0, lo, hi, c)
                for c in (48, 64, 80)]
        print(f"edge y={y_edge}: predicted blue-red row offset {pred:+.2f} px; "
              f"measured {', '.join(f'{m:+.2f}' for m in meas)} px")


if __name__ == "__main__":
    main()
