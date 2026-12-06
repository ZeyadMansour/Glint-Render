"""Python replica of the planar MNEE solver in crates/glint-shaders/wgsl/common/mnee.wgsl,
plus an independent dense f64 root count used as ground truth.

The replica follows the WGSL step for step (samples, silhouette recovery, fold detection,
Illinois refinement, acceptance rule, de-duplication) in a chosen float type. In float32 it
approximates the GPU (transcendentals round differently, so it is not bit-exact); in float64
it shows what the same algorithm does without f32 cancellation.

`dense_roots` does not use the solver at all: it samples g on a fine grid over the visible arc,
brackets every sign change and bisects it in f64, and flags near-tangent extrema (fold pairs too
close to resolve). It is the reference for "which chains exist".

Scene: the water sphere of `Scene::glass_water_caustic` (crates/glint-core/src/scene.rs).
"""

import math
import os

import numpy as np

CENTER = (0.0, 0.6, 0.0)
RADIUS = 0.6
IOR = 1.33
LIGHT_Y = 2.0
LIGHT_HALF = 0.15
LIGHT_AREA = (2 * LIGHT_HALF) ** 2
LIGHT_NORMAL = (0.0, -1.0, 0.0)

# mnee.wgsl constants.
SAMPLES = 24
REFINE = 20
REFINE_EPS = 1e-6
FOLD_ITERS = 14
GOLDEN = 0.618034
MAX_CHAINS = 4
G_BRACKET = 1.0
INVALID = 10.0
ROOT_TOL = 3e-6
PHI_RES = 2e-6
EDGE_ITERS = 12
# MNEE_JAC_MAX (keep in step with mnee.wgsl); run.sh sets the variable to the cut-off it checks.
JAC_MAX = float(os.environ.get("MNEE_JAC_MAX", "2.0"))


class Solver:
    """mnee_trace / mnee_plane / mnee_g / mnee_refine / mnee_solve in float type `dtype`."""

    def __init__(self, dtype=np.float32):
        self.F = dtype
        F = dtype
        self.c = np.array(CENTER, dtype=F)
        self.r = F(RADIUS)
        self.ior = F(IOR)

    def _v(self, x):
        return np.asarray(x, dtype=self.F)

    def norm(self, v):
        return v / self.F(np.sqrt(np.dot(v, v)))

    def refract(self, d, n, eta):
        F = self.F
        cos_i = -np.dot(n, d)
        k = F(1.0) - eta * eta * (F(1.0) - cos_i * cos_i)
        if k < 0:
            return None
        return (d * eta + n * (eta * cos_i - F(np.sqrt(k)))).astype(F)

    def trace(self, x1, w):
        F = self.F
        oc = x1 - self.c
        b = np.dot(oc, w)
        disc = b * b - (np.dot(oc, oc) - self.r * self.r)
        if disc <= 0:
            return None
        t1 = -b - F(np.sqrt(disc))
        if t1 <= 0:
            return None
        x2 = (x1 + w * t1).astype(F)
        n2 = ((x2 - self.c) / self.r).astype(F)
        d2 = self.refract(w, n2, F(1.0) / self.ior)
        if d2 is None:
            return None
        t2 = F(-2.0) * np.dot(x2 - self.c, d2)
        if t2 <= 0:
            return None
        x3 = (x2 + d2 * t2).astype(F)
        n3 = ((x3 - self.c) / self.r).astype(F)
        d3 = self.refract(d2, -n3, self.ior)
        if d3 is None:
            return None
        return x2, x3, d3

    def plane(self, x1, y):
        F = self.F
        to_c = self.c - x1
        dist = F(np.sqrt(np.dot(to_c, to_c)))
        if dist <= self.r * F(1.0001):
            return None
        e1 = (to_c / dist).astype(F)
        to_y = y - x1
        perp = (to_y - e1 * np.dot(to_y, e1)).astype(F)
        pl_len = F(np.sqrt(np.dot(perp, perp)))
        if pl_len < F(1e-6) * F(np.sqrt(np.dot(to_y, to_y))):
            return None
        e2 = (perp / pl_len).astype(F)
        pn = np.cross(e1, e2).astype(F)
        phi_max = F(np.arcsin(self.r / dist)) * F(1.0 - 1e-4)
        return e1, e2, pn, phi_max

    def dir(self, pl, phi):
        F = self.F
        return (pl[0] * F(np.cos(F(phi))) + pl[1] * F(np.sin(F(phi)))).astype(F)

    def g(self, x1, y, pl, phi):
        F = self.F
        ch = self.trace(x1, self.dir(pl, phi))
        if ch is None:
            return F(INVALID)
        to = self.norm((y - ch[1]).astype(F))
        sn = np.dot(np.cross(ch[2], to), pl[2])
        if np.dot(ch[2], to) > 0:
            return F(sn)
        return F((1.0 if sn >= 0 else -1.0)) * (F(2.0) - F(abs(sn)))

    def refine(self, x1, y, pl, a0, b0):
        F = self.F
        a, b = F(a0), F(b0)
        fa, fb = self.g(x1, y, pl, a), self.g(x1, y, pl, b)
        if fa >= INVALID or fb >= INVALID or np.sign(fa) == np.sign(fb):
            return INVALID
        m = F(0.5) * (a + b)
        fm = fa
        side = 0
        for _ in range(REFINE):
            m = F((a * fb - b * fa) / (fb - fa))
            fm = self.g(x1, y, pl, m)
            if fm >= INVALID:
                return INVALID
            if abs(fm) < REFINE_EPS:
                break
            if np.sign(fm) == np.sign(fb):
                b, fb = m, fm
                if side == -1:
                    fa = fa * F(0.5)
                side = -1
            else:
                a, fa = m, fm
                if side == 1:
                    fb = fb * F(0.5)
                side = 1
        if abs(fm) > ROOT_TOL and abs(b - a) > PHI_RES:
            return INVALID
        return m

    def solve(self, x1, y, pl):
        F = self.F
        roots = []

        def push(phi):
            if phi < INVALID and len(roots) < MAX_CHAINS:
                if all(abs(r - phi) >= 1e-4 for r in roots):
                    roots.append(phi)

        pm = pl[3]
        step = F(2.0) * pm / F(SAMPLES)
        ps = [F(-pm + step * F(k)) for k in range(SAMPLES + 1)]
        gs = [self.g(x1, y, pl, p) for p in ps]
        # Silhouette recovery of invalid end samples.
        for ke, kn in ((0, 1), (SAMPLES, SAMPLES - 1)):
            if gs[ke] >= INVALID and gs[kn] < INVALID:
                bad, good, gg = ps[ke], ps[kn], gs[kn]
                for _ in range(EDGE_ITERS):
                    mid = F(0.5) * (bad + good)
                    gm = self.g(x1, y, pl, mid)
                    if gm >= INVALID:
                        bad = mid
                    else:
                        good, gg = mid, gm
                if good != ps[kn]:
                    ps[ke], gs[ke] = good, gg
        for k in range(SAMPLES):
            ga, gb = gs[k], gs[k + 1]
            if ga >= INVALID or gb >= INVALID:
                continue
            if abs(ga) >= G_BRACKET or abs(gb) >= G_BRACKET:
                continue
            pa, pb = ps[k], ps[k + 1]
            if np.sign(ga) != np.sign(gb):
                push(self.refine(x1, y, pl, pa, pb))
                continue
            s = np.sign(ga)
            lo = k if k == 0 else k - 1
            hi = min(k + 2, SAMPLES)
            left_higher = lo == k or gs[lo] >= INVALID or s * gs[lo] >= s * ga
            right_higher = hi == k + 1 or gs[hi] >= INVALID or s * gs[hi] >= s * gb
            if not (left_higher and right_higher):
                continue
            slope = F(0.0)
            if lo != k and gs[lo] < INVALID:
                slope = max(slope, abs(ga - gs[lo]))
            if hi != k + 1 and gs[hi] < INVALID:
                slope = max(slope, abs(gb - gs[hi]))
            slope = max(slope, abs(gb - ga))
            if min(s * ga, s * gb) > F(2.0) * slope:
                continue
            a, b = pa, pb
            m1 = F(b - F(GOLDEN) * (b - a))
            m2 = F(a + F(GOLDEN) * (b - a))
            f1, f2 = self.g(x1, y, pl, m1), self.g(x1, y, pl, m2)
            split = INVALID
            for _ in range(FOLD_ITERS):
                if f1 >= INVALID or f2 >= INVALID:
                    break
                if s * f1 <= 0:
                    split = m1
                    break
                if s * f2 <= 0:
                    split = m2
                    break
                if s * f1 < s * f2:
                    b, m2, f2 = m2, m1, f1
                    m1 = F(b - F(GOLDEN) * (b - a))
                    f1 = self.g(x1, y, pl, m1)
                else:
                    a, m1, f1 = m1, m2, f2
                    m2 = F(a + F(GOLDEN) * (b - a))
                    f2 = self.g(x1, y, pl, m2)
            if split < INVALID:
                push(self.refine(x1, y, pl, pa, split))
                push(self.refine(x1, y, pl, split, pb))
        return roots

    def roots(self, x1, y):
        """Solver roots for floor point x1 and light point y (both 3-vectors), or [] if the plane
        is degenerate."""
        x1, y = self._v(x1), self._v(y)
        pl = self.plane(x1, y)
        if pl is None:
            return [], None
        return self.solve(x1, y, pl), pl


# ---------------------------------------------------------------------------------------------
# Ground truth (f64, independent of the solver).

_C = np.array(CENTER)


def _trace_vec(x1, w):
    """Vectorised f64 mnee_trace over directions w (N×3). Returns valid mask, x3, d3."""
    oc = x1 - _C
    b = w @ oc
    disc = b * b - (oc @ oc - RADIUS * RADIUS)
    ok = disc > 0
    t1 = -b - np.sqrt(np.where(ok, disc, 0.0))
    ok &= t1 > 0
    x2 = x1 + w * t1[:, None]
    n2 = (x2 - _C) / RADIUS
    eta = 1.0 / IOR
    ci = -np.sum(n2 * w, axis=1)
    k = 1 - eta * eta * (1 - ci * ci)
    ok &= k >= 0
    d2 = w * eta + n2 * (eta * ci - np.sqrt(np.where(k >= 0, k, 0.0)))[:, None]
    t2 = -2 * np.sum((x2 - _C) * d2, axis=1)
    ok &= t2 > 0
    x3 = x2 + d2 * t2[:, None]
    n3 = -(x3 - _C) / RADIUS
    ci = -np.sum(n3 * d2, axis=1)
    k = 1 - IOR * IOR * (1 - ci * ci)
    ok &= k >= 0
    d3 = d2 * IOR + n3 * (IOR * ci - np.sqrt(np.where(k >= 0, k, 0.0)))[:, None]
    return ok, x3, d3


def plane64(x1, y):
    to_c = _C - x1
    dist = np.linalg.norm(to_c)
    if dist <= RADIUS * 1.0001:
        return None
    e1 = to_c / dist
    to_y = y - x1
    perp = to_y - e1 * (to_y @ e1)
    if np.linalg.norm(perp) < 1e-6 * np.linalg.norm(to_y):
        return None
    e2 = perp / np.linalg.norm(perp)
    return e1, e2, np.cross(e1, e2), math.asin(RADIUS / dist)


def g64(x1, y, pl, phis):
    phis = np.atleast_1d(np.asarray(phis, dtype=np.float64))
    w = np.outer(np.cos(phis), pl[0]) + np.outer(np.sin(phis), pl[1])
    ok, x3, d3 = _trace_vec(x1, w)
    to = y - x3
    to /= np.linalg.norm(to, axis=1)[:, None]
    sn = np.cross(d3, to) @ pl[2]
    fwd = np.sum(d3 * to, axis=1) > 0
    g = np.where(fwd, sn, np.where(sn >= 0, 1.0, -1.0) * (2 - np.abs(sn)))
    return np.where(ok, g, INVALID)


def land64(x1, w):
    ok, x3, d3 = _trace_vec(x1, w[None, :])
    if not ok[0] or d3[0, 1] <= 0:
        return None
    return x3[0] + d3[0] * ((LIGHT_Y - x3[0, 1]) / d3[0, 1])


def jacobian64(x1, w, eps=1e-7):
    """dω1/dA_y by central differences of the map direction -> light plane (f64)."""
    h = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0])
    ta = np.cross(w, h)
    ta /= np.linalg.norm(ta)
    tb = np.cross(w, ta)
    pts = []
    for t in (ta, tb):
        for s in (1, -1):
            v = w + s * eps * t
            p = land64(x1, v / np.linalg.norm(v))
            if p is None:
                return math.inf
            pts.append(p)
    da = (pts[0] - pts[1]) / (2 * eps)
    db = (pts[2] - pts[3]) / (2 * eps)
    det = abs(np.cross(da, db)[1])
    return math.inf if det == 0 else 1.0 / det


def dense_roots(x1, y, n=40001, fold_tol=1e-4):
    """Ground-truth chains x1 -> sphere -> y.

    Returns (roots, folds, phi_max): roots as a list of dicts (phi, inside the solver's arc,
    jac·A, in MNEE's domain), and the number of near-tangent extrema of g (|g| < fold_tol without
    a sign change on the grid), where a root pair may or may not exist below grid resolution.
    """
    x1 = np.asarray(x1, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    pl = plane64(x1, y)
    if pl is None:
        return None, 0, 0.0
    pm_full = pl[3] * (1 - 1e-9)
    pm_solver = pl[3] * (1 - 1e-4)
    phis = np.linspace(-pm_full, pm_full, n)
    g = g64(x1, y, pl, phis)
    valid = g < INVALID
    inner = valid & (np.abs(g) < G_BRACKET)
    roots = []
    for i in np.nonzero(inner[:-1] & inner[1:] & (np.sign(g[:-1]) != np.sign(g[1:])))[0]:
        a, b, fa = phis[i], phis[i + 1], g[i]
        for _ in range(60):
            m = 0.5 * (a + b)
            fm = g64(x1, y, pl, m)[0]
            if np.sign(fm) == np.sign(fa):
                a, fa = m, fm
            else:
                b = m
        phi = 0.5 * (a + b)
        w = pl[0] * math.cos(phi) + pl[1] * math.sin(phi)
        jac = jacobian64(x1, w)
        ok, x3, d3 = _trace_vec(x1, w[None, :])
        reaches = bool(ok[0]) and w[1] > 0 and d3[0, 1] > 0
        roots.append(
            {
                "phi": phi,
                "in_arc": abs(phi) < pm_solver,
                "jacA": jac * LIGHT_AREA,
                "in_domain": reaches and jac * LIGHT_AREA < JAC_MAX,
            }
        )
    # Near-tangent extrema: interior local minima of |g| below fold_tol with no sign change.
    folds = 0
    a = np.abs(g)
    for i in range(1, n - 1):
        if inner[i - 1] and inner[i] and inner[i + 1] and a[i] < fold_tol:
            if a[i] <= a[i - 1] and a[i] <= a[i + 1]:
                if np.sign(g[i - 1]) == np.sign(g[i + 1]) == np.sign(g[i]):
                    folds += 1
    return roots, folds, pl[3]
