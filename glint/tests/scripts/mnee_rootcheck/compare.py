"""Compare GPU root counts (from caustic_dump on the patched kernel) with the Python replica
(f32 and f64) and with the dense f64 ground truth.

Usage (from glint/tests/scripts/mnee_rootcheck): python3 compare.py DUMP.f32 [OUT.json]

Per (floor point, light point) pair it reports:
  * GPU roots vs f32 replica vs f64 replica vs ground truth (roots inside the solver's arc);
  * GPU in-domain chains vs ground-truth in-domain chains. A difference here would matter for
    unbiasedness: an in-domain chain MNEE misses is lost energy (the BSDF side gives it its MIS
    weight assuming MNEE samples it), an extra one is counted twice. Roots outside the domain
    (jac·A >= JAC_MAX, near caustic folds) belong to BSDF sampling, so missing them is harmless.
Pairs near a fold (a near-tangent extremum of g on the dense grid, or a root with jac·A within
1% of the cut-off) are listed separately: there f32 and f64 can legitimately disagree.
"""

import json
import sys
from collections import Counter

import numpy as np

import solver as S
from points import N_LIGHT, WIDTH, floor_points, light_points


def main():
    dump = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    img = np.fromfile(dump, dtype="<f4").reshape(WIDTH * WIDTH, 3)
    floor, light = floor_points(), light_points()
    s32, s64 = S.Solver(np.float32), S.Solver(np.float64)
    rows = []
    unprobed = 0
    for fi, (fx, fz) in enumerate(floor):
        x1 = np.array([fx, 0.0, fz], dtype=np.float64)
        for li, (lx, lz) in enumerate(light):
            q = fi * N_LIGHT + li
            r, gd, mark = img[q]
            if mark != 1.0:
                unprobed += 1
                continue
            y = np.array([lx, 2.0, lz], dtype=np.float64)
            truth, folds, _ = S.dense_roots(x1, y)
            truth = truth or []
            t_arc = [t for t in truth if t["in_arc"]]
            t_dom = [t for t in t_arc if t["in_domain"]]
            near_cut = any(abs(t["jacA"] / S.JAC_MAX - 1) < 0.01 for t in t_arc)
            rows.append(
                {
                    "floor": [float(fx), float(fz)],
                    "light": [float(lx), float(lz)],
                    "gpu": int(r),
                    "gpu_domain": int(gd),
                    "f32": len(s32.roots(x1, y)[0]),
                    "f64": len(s64.roots(x1, y)[0]),
                    "truth": len(t_arc),
                    "truth_domain": len(t_dom),
                    "truth_outside_arc": len(truth) - len(t_arc),
                    "near_fold": folds > 0 or near_cut,
                    "jacA": [round(t["jacA"], 4) for t in t_arc],
                }
            )
    n = len(rows)
    print(f"pairs probed: {n} (unprobed pixels: {unprobed})")
    print("root-count distribution (truth):", dict(sorted(Counter(r["truth"] for r in rows).items())))
    for a, b in (("gpu", "truth"), ("gpu", "f32"), ("f32", "f64"), ("f64", "truth"), ("gpu_domain", "truth_domain")):
        bad = [r for r in rows if r[a] != r[b]]
        nf = sum(1 for r in bad if r["near_fold"])
        print(f"{a:>10} vs {b:<12}: {n - len(bad)}/{n} agree; {len(bad)} differ ({nf} near a fold)")
    bad_dom = [r for r in rows if r["gpu_domain"] != r["truth_domain"]]
    print(f"in-domain mismatches away from folds: {sum(1 for r in bad_dom if not r['near_fold'])}")
    for r in bad_dom[:20]:
        print("  ", json.dumps(r))
    bad_cnt = [r for r in rows if r["gpu"] != r["truth"] and r not in bad_dom]
    if bad_cnt:
        print("count mismatches with matching in-domain counts (out-of-domain roots only):")
        for r in bad_cnt[:20]:
            print("  ", json.dumps(r))
    if out:
        json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    main()
