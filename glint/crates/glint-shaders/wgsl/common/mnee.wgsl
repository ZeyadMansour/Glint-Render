// common/mnee.wgsl
// Manifold next-event estimation (MNEE) through smooth glass spheres (M6).
// CPU twin: glint_core::manifold::{trace_chain, planar_chains, lens_jacobian};
// write-up: docs/research/manifold-nee.md.
//
// Symmetry reduction. Snell's law at a sphere keeps a ray in its plane of incidence, which
// contains the normal and therefore the centre. A refractive chain x1 -> x2 (entry) -> x3 (exit)
// -> y therefore lies in the plane through x1, y and the centre c, and is a function of one angle
// phi: the direction from x1 within that plane, measured from the axis x1 -> c. The chains to y
// are the roots of g(phi), a signed, monotone measure of the in-plane angle between the outgoing
// ray and the direction from x3 to y. The manifold walk is 1D root finding with bounded iterations:
//   * bracket: MNEE_SAMPLES + 1 samples of g across the visible arc |phi| < asin(r / |c - x1|);
//   * fold detection: where two roots merge (a caustic fold), g has a local extremum towards zero
//     without a sign change; golden-section search on the extremum finds a point past zero, and
//     the interval is split there;
//   * refine: at most MNEE_REFINE Illinois (regula falsi) steps per bracket; a root is accepted
//     if |g| < MNEE_ROOT_TOL.
// Light-area Jacobian: dω1/dA_y is the inverse determinant of the forward map from directions at
// x1 to points on the light plane, from exact ray differentials through both refractions
// (central differences straddle caustic folds, where the map turns back, and inflate it).
//
// Robust fallback (unbiasedness). Chains the solver misses are left to BSDF sampling with weight
// 1; found chains are MIS-weighted (power heuristic) between MNEE (solid-angle density
// p_area / (dω1/dA_y)) and BSDF sampling (p_bsdf(ω1) · T, where T = (1 - R2)(1 - R3) is the
// probability of the two transmission branches in glass_sample). Every chain is counted once.
//
// Inputs:  a shading point x1, a light point y and its normal, a sphere (centre, radius, index of
//          refraction); `params.light_area` (common/trace.wgsl) for the ownership test.
// Outputs: mnee_solve: up to MNEE_MAX_CHAINS in-plane angles of chains x1 -> sphere -> y;
//          mnee_jacobian: dω1/dA_y of a chain; mnee_bsdf_weight: the BSDF-side MIS weight.
// Invariants: pure functions (no bindings written); MNEE and BSDF sampling decide ownership with
//          the same mnee_in_domain test on the same chain, so every chain is counted once.
//          Checked against a dense f64 root count by tests/scripts/mnee_rootcheck.

const MNEE_SAMPLES: u32 = 24u;
const MNEE_REFINE: u32 = 20u;
const MNEE_REFINE_EPS: f32 = 1e-6;
const MNEE_FOLD_ITERS: u32 = 14u;
const MNEE_GOLDEN: f32 = 0.618034;
const MNEE_MAX_CHAINS: u32 = 4u;
const MNEE_G_BRACKET: f32 = 1.0; // |g| below this <=> the ray points within 90° of y
const MNEE_INVALID: f32 = 10.0;
const MNEE_ROOT_TOL: f32 = 3e-6;
const MNEE_PHI_RES: f32 = 2e-6;
// MNEE's share of path space: chains with dω1/dA_y · light_area below this. Chains closer to a
// caustic fold (where dω1/dA_y diverges and root pairs merge) belong to BSDF sampling alone.
// Both strategies evaluate this on the chain itself, so the partition never depends on whether
// two f32 solver runs agree about a near-degenerate root pair. 2.0 from the cut-off sweep in
// docs/research/manifold-nee.md (variance falls up to 2 and is flat beyond; all values unbiased).
const MNEE_JAC_MAX: f32 = 2.0;
// Bisection steps locating the silhouette edge of an invalid end sample (step / 2^n).
const MNEE_EDGE_ITERS: u32 = 12u;

struct MneeChain {
    ok: bool,
    x2: vec3<f32>,
    x3: vec3<f32>,
    d3: vec3<f32>,
}

struct MneePlane {
    ok: bool,
    e1: vec3<f32>,
    e2: vec3<f32>,
    pn: vec3<f32>,
    phi_max: f32,
}

struct MneeRoots {
    n: u32,
    phi: array<f32, 4>,
}

// Refract unit d through unit normal n facing against d (n·d < 0), eta = n_i / n_t.
fn mnee_refract(d: vec3<f32>, n: vec3<f32>, eta: f32, out_d: ptr<function, vec3<f32>>) -> bool {
    let cos_i = -dot(n, d);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if (k < 0.0) {
        return false;
    }
    *out_d = d * eta + n * (eta * cos_i - sqrt(k)); // unit for unit d and n
    return true;
}

// The chain leaving x1 in direction w: entry, refraction, exit, refraction (sphere c, r; index ior).
fn mnee_trace(x1: vec3<f32>, w: vec3<f32>, c: vec3<f32>, r: f32, ior: f32) -> MneeChain {
    var out: MneeChain;
    out.ok = false;
    let oc = x1 - c;
    let b = dot(oc, w);
    let disc = b * b - (dot(oc, oc) - r * r);
    if (disc <= 0.0) {
        return out;
    }
    let t1 = -b - sqrt(disc);
    if (t1 <= 0.0) {
        return out;
    }
    let x2 = x1 + w * t1;
    let n2 = (x2 - c) / r;
    var d2: vec3<f32>;
    if (!mnee_refract(w, n2, 1.0 / ior, &d2)) {
        return out;
    }
    // A chord that starts on the sphere leaves it after t = -2 (x2 - c)·d2.
    let t2 = -2.0 * dot(x2 - c, d2);
    if (t2 <= 0.0) {
        return out;
    }
    let x3 = x2 + d2 * t2;
    let n3 = (x3 - c) / r;
    var d3: vec3<f32>;
    if (!mnee_refract(d2, -n3, ior, &d3)) {
        return out;
    }
    out.ok = true;
    out.x2 = x2;
    out.x3 = x3;
    out.d3 = d3;
    return out;
}

// The plane through x1, y and the centre, with its in-plane basis and the visible half-arc.
fn mnee_plane(x1: vec3<f32>, y: vec3<f32>, c: vec3<f32>, r: f32) -> MneePlane {
    var pl: MneePlane;
    pl.ok = false;
    let to_c = c - x1;
    let dist = length(to_c);
    if (dist <= r * 1.0001) {
        return pl;
    }
    pl.e1 = to_c / dist;
    let to_y = y - x1;
    let perp = to_y - pl.e1 * dot(to_y, pl.e1);
    let pl_len = length(perp);
    if (pl_len < 1e-6 * length(to_y)) {
        return pl; // x1, c and y collinear: left to BSDF sampling
    }
    pl.e2 = perp / pl_len;
    pl.pn = cross(pl.e1, pl.e2);
    pl.phi_max = asin(r / dist) * (1.0 - 1e-4);
    pl.ok = true;
    return pl;
}

fn mnee_dir(pl: MneePlane, phi: f32) -> vec3<f32> {
    return pl.e1 * cos(phi) + pl.e2 * sin(phi);
}

// Signed in-plane miss of the outgoing ray against y (see below), or MNEE_INVALID if the chain
// fails.
fn mnee_g(x1: vec3<f32>, y: vec3<f32>, c: vec3<f32>, r: f32, ior: f32, pl: MneePlane, phi: f32) -> f32 {
    let ch = mnee_trace(x1, mnee_dir(pl, phi), c, r, ior);
    if (!ch.ok) {
        return MNEE_INVALID;
    }
    let to = normalize(y - ch.x3);
    // A continuous, monotone stand-in for the signed angle a in (-pi, pi) without atan2:
    // sin(a) where cos(a) > 0, else sign(sin a)(2 - |sin a|); |g| < 1 <=> |a| < pi/2.
    let sn = dot(cross(ch.d3, to), pl.pn);
    if (dot(ch.d3, to) > 0.0) {
        return sn;
    }
    return select(-1.0, 1.0, sn >= 0.0) * (2.0 - abs(sn));
}

// Illinois (modified regula falsi) on a sign-changing bracket; the root angle, or MNEE_INVALID.
// Superlinear on the smooth g, so MNEE_REFINE steps reach f32 precision.
fn mnee_refine(x1: vec3<f32>, y: vec3<f32>, c: vec3<f32>, r: f32, ior: f32, pl: MneePlane, a0: f32, b0: f32) -> f32 {
    var a = a0;
    var b = b0;
    var fa = mnee_g(x1, y, c, r, ior, pl, a);
    var fb = mnee_g(x1, y, c, r, ior, pl, b);
    if (fa >= MNEE_INVALID || fb >= MNEE_INVALID || sign(fa) == sign(fb)) {
        return MNEE_INVALID;
    }
    var m = 0.5 * (a + b);
    var fm = fa;
    var side = 0;
    for (var i = 0u; i < MNEE_REFINE; i++) {
        m = (a * fb - b * fa) / (fb - fa);
        fm = mnee_g(x1, y, c, r, ior, pl, m);
        if (fm >= MNEE_INVALID) {
            return MNEE_INVALID;
        }
        if (abs(fm) < MNEE_REFINE_EPS) {
            break;
        }
        if (sign(fm) == sign(fb)) {
            b = m;
            fb = fm;
            if (side == -1) {
                fa *= 0.5;
            }
            side = -1;
        } else {
            a = m;
            fa = fm;
            if (side == 1) {
                fb *= 0.5;
            }
            side = 1;
        }
    }
    // Accept on a small residual, or once the bracket is down to f32 angular resolution: where g
    // is steep (outer arc) the residual at the nearest representable angle can exceed the
    // tolerance although the root is resolved.
    if (abs(fm) > MNEE_ROOT_TOL && abs(b - a) > MNEE_PHI_RES) {
        return MNEE_INVALID;
    }
    return m;
}

fn mnee_push(roots: ptr<function, MneeRoots>, phi: f32) {
    if (phi < MNEE_INVALID && (*roots).n < MNEE_MAX_CHAINS) {
        for (var i = 0u; i < (*roots).n; i++) {
            if (abs((*roots).phi[i] - phi) < 1e-4) {
                return; // the same chain again
            }
        }
        (*roots).phi[(*roots).n] = phi;
        (*roots).n += 1u;
    }
}

// All chains x1 -> sphere -> y, as in-plane angles.
fn mnee_solve(x1: vec3<f32>, y: vec3<f32>, c: vec3<f32>, r: f32, ior: f32, pl: MneePlane) -> MneeRoots {
    var roots: MneeRoots;
    roots.n = 0u;
    var gs: array<f32, 25>;
    let step = 2.0 * pl.phi_max / f32(MNEE_SAMPLES);
    var ps: array<f32, 25>;
    for (var k = 0u; k <= MNEE_SAMPLES; k++) {
        ps[k] = -pl.phi_max + step * f32(k);
        gs[k] = mnee_g(x1, y, c, r, ior, pl, ps[k]);
    }
    // The end samples graze the silhouette, where the f32 ray-sphere discriminant can cancel to
    // zero although the chain exists: pull an invalid end sample in to the outermost valid angle,
    // so the outer cells (which hold the fold roots nearest the silhouette) are still bracketed.
    for (var e = 0u; e < 2u; e++) {
        let ke = select(0u, MNEE_SAMPLES, e == 1u);
        let kn = select(1u, MNEE_SAMPLES - 1u, e == 1u);
        if (gs[ke] >= MNEE_INVALID && gs[kn] < MNEE_INVALID) {
            var bad = ps[ke];
            var good = ps[kn];
            var gg = gs[kn];
            for (var i = 0u; i < MNEE_EDGE_ITERS; i++) {
                let mid = 0.5 * (bad + good);
                let gm = mnee_g(x1, y, c, r, ior, pl, mid);
                if (gm >= MNEE_INVALID) {
                    bad = mid;
                } else {
                    good = mid;
                    gg = gm;
                }
            }
            if (good != ps[kn]) {
                ps[ke] = good;
                gs[ke] = gg;
            }
        }
    }
    for (var k = 0u; k < MNEE_SAMPLES; k++) {
        let ga = gs[k];
        let gb = gs[k + 1u];
        if (ga >= MNEE_INVALID || gb >= MNEE_INVALID) {
            continue;
        }
        if (abs(ga) >= MNEE_G_BRACKET || abs(gb) >= MNEE_G_BRACKET) {
            continue;
        }
        let pa = ps[k];
        let pb = ps[k + 1u];
        if (sign(ga) != sign(gb)) {
            mnee_push(&roots, mnee_refine(x1, y, c, r, ior, pl, pa, pb));
            continue;
        }
        // Same sign: a merging root pair shows up as a local extremum of g towards zero.
        let s = sign(ga);
        let lo = select(k - 1u, k, k == 0u);
        let hi = min(k + 2u, MNEE_SAMPLES);
        let left_higher = lo == k || gs[lo] >= MNEE_INVALID || s * gs[lo] >= s * ga;
        let right_higher = hi == k + 1u || gs[hi] >= MNEE_INVALID || s * gs[hi] >= s * gb;
        if (!(left_higher && right_higher)) {
            continue;
        }
        // The pair can only reach zero if g dips by about the neighbouring slope.
        var slope = 0.0;
        if (lo != k && gs[lo] < MNEE_INVALID) {
            slope = max(slope, abs(ga - gs[lo]));
        }
        if (hi != k + 1u && gs[hi] < MNEE_INVALID) {
            slope = max(slope, abs(gb - gs[hi]));
        }
        slope = max(slope, abs(gb - ga));
        if (min(s * ga, s * gb) > 2.0 * slope) {
            continue;
        }
        // Golden-section search for the extremum of s·g; stops as soon as g changes sign.
        var a = pa;
        var b = pb;
        var m1 = b - MNEE_GOLDEN * (b - a);
        var m2 = a + MNEE_GOLDEN * (b - a);
        var f1 = mnee_g(x1, y, c, r, ior, pl, m1);
        var f2 = mnee_g(x1, y, c, r, ior, pl, m2);
        var split = MNEE_INVALID;
        for (var i = 0u; i < MNEE_FOLD_ITERS; i++) {
            if (f1 >= MNEE_INVALID || f2 >= MNEE_INVALID) {
                break;
            }
            if (s * f1 <= 0.0) {
                split = m1;
                break;
            }
            if (s * f2 <= 0.0) {
                split = m2;
                break;
            }
            if (s * f1 < s * f2) {
                b = m2;
                m2 = m1;
                f2 = f1;
                m1 = b - MNEE_GOLDEN * (b - a);
                f1 = mnee_g(x1, y, c, r, ior, pl, m1);
            } else {
                a = m1;
                m1 = m2;
                f1 = f2;
                m2 = a + MNEE_GOLDEN * (b - a);
                f2 = mnee_g(x1, y, c, r, ior, pl, m2);
            }
        }
        if (split < MNEE_INVALID) {
            mnee_push(&roots, mnee_refine(x1, y, c, r, ior, pl, pa, split));
            mnee_push(&roots, mnee_refine(x1, y, c, r, ior, pl, split, pb));
        }
    }
    return roots;
}

// Ray differentials through the chain (forward-mode chain rule): position o, direction d and
// their derivatives do_, dd with respect to one tangent perturbation of the start direction.
struct MneeDiff {
    ok: bool,
    o: vec3<f32>,
    d: vec3<f32>,
    do_: vec3<f32>,
    dd: vec3<f32>,
}

// Advance a ray differential to the sphere: the entry (first root) if `entry`, else the exit of
// a chord starting on the sphere. The hit point's derivative follows from |x - c|² = r².
fn mnee_diff_hit(r0: MneeDiff, c: vec3<f32>, r: f32, entry: bool) -> MneeDiff {
    var out = r0;
    out.ok = false;
    var t: f32;
    if (entry) {
        let oc = r0.o - c;
        let b = dot(oc, r0.d);
        let disc = b * b - (dot(oc, oc) - r * r);
        if (disc <= 0.0) {
            return out;
        }
        t = -b - sqrt(disc);
    } else {
        t = -2.0 * dot(r0.o - c, r0.d);
    }
    if (t <= 0.0) {
        return out;
    }
    let x = r0.o + r0.d * t;
    let xc = x - c;
    let den = dot(xc, r0.d);
    if (abs(den) < 1e-12) {
        return out;
    }
    let dt = -dot(xc, r0.do_ + r0.dd * t) / den;
    out.o = x;
    out.do_ = r0.do_ + r0.dd * t + r0.d * dt;
    out.ok = true;
    return out;
}

// Refract a ray differential at its current point; n and dn are the facing normal (n·d < 0) and
// its derivative, eta = n_i / n_t.
fn mnee_diff_refract(r0: MneeDiff, n: vec3<f32>, dn: vec3<f32>, eta: f32) -> MneeDiff {
    var out = r0;
    out.ok = false;
    let cos_i = -dot(n, r0.d);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if (k <= 0.0) {
        return out;
    }
    let cos_t = sqrt(k);
    let dcos_i = -(dot(dn, r0.d) + dot(n, r0.dd));
    let dcos_t = eta * eta * cos_i * dcos_i / cos_t;
    let a = eta * cos_i - cos_t;
    out.d = r0.d * eta + n * a;
    out.dd = r0.dd * eta + n * (eta * dcos_i - dcos_t) + dn * a;
    out.ok = true;
    return out;
}

// Derivative of the point where the chain leaving x1 along w meets the light plane (through y0,
// normal nl), for the start-direction perturbation dw (perpendicular to w).
fn mnee_light_deriv(x1: vec3<f32>, w: vec3<f32>, dw: vec3<f32>, c: vec3<f32>, r: f32, ior: f32, y0: vec3<f32>, nl: vec3<f32>, out_dp: ptr<function, vec3<f32>>) -> bool {
    var rd: MneeDiff;
    rd.ok = true;
    rd.o = x1;
    rd.d = w;
    rd.do_ = vec3<f32>(0.0);
    rd.dd = dw;
    rd = mnee_diff_hit(rd, c, r, true);
    if (!rd.ok) {
        return false;
    }
    rd = mnee_diff_refract(rd, (rd.o - c) / r, rd.do_ / r, 1.0 / ior);
    if (!rd.ok) {
        return false;
    }
    rd = mnee_diff_hit(rd, c, r, false);
    if (!rd.ok) {
        return false;
    }
    rd = mnee_diff_refract(rd, -(rd.o - c) / r, -rd.do_ / r, ior);
    if (!rd.ok) {
        return false;
    }
    let den = dot(rd.d, nl);
    if (abs(den) < 1e-8) {
        return false;
    }
    let t = dot(y0 - rd.o, nl) / den;
    if (t <= 0.0) {
        return false;
    }
    let dt = -(dot(rd.do_, nl) + t * dot(rd.dd, nl)) / den;
    *out_dp = rd.do_ + rd.dd * t + rd.d * dt;
    return true;
}

// dω1/dA_y for the chain leaving x1 along w (0 on failure): the inverse of the area that a unit
// solid angle around w covers on the light plane, from exact ray differentials.
fn mnee_jacobian(x1: vec3<f32>, w: vec3<f32>, c: vec3<f32>, r: f32, ior: f32, y0: vec3<f32>, nl: vec3<f32>) -> f32 {
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(w.x) < 0.9);
    let ta = normalize(cross(w, helper));
    let tb = cross(w, ta);
    var da: vec3<f32>;
    var db: vec3<f32>;
    if (!mnee_light_deriv(x1, w, ta, c, r, ior, y0, nl, &da)) {
        return 0.0;
    }
    if (!mnee_light_deriv(x1, w, tb, c, r, ior, y0, nl, &db)) {
        return 0.0;
    }
    let area_per_sr = abs(dot(cross(da, db), nl));
    if (!(area_per_sr > 0.0)) {
        return 0.0;
    }
    return 1.0 / area_per_sr;
}

// Transmittance (1 - R2)(1 - R3) of a chain: also the probability that glass_sample picks both
// transmission branches.
fn mnee_transmittance(w1: vec3<f32>, ch: MneeChain, c: vec3<f32>, r: f32, ior: f32) -> f32 {
    let n2 = (ch.x2 - c) / r;
    let n3 = (ch.x3 - c) / r;
    let d2 = normalize(ch.x3 - ch.x2);
    let f2 = fresnel_dielectric(-dot(w1, n2), ior);
    let f3 = fresnel_dielectric(dot(d2, n3), 1.0 / ior);
    return (1.0 - f2) * (1.0 - f3);
}

// Whether a chain with Jacobian dω1/dA_y = jac is in MNEE's share of path space.
fn mnee_in_domain(jac: f32) -> bool {
    return jac > 0.0 && jac * params.light_area < MNEE_JAC_MAX;
}

// MIS weight for a BSDF-sampled path x1 -> (entry x2_hit, exit) of sphere si -> emitter at y
// (light-plane normal nl). pb_dir is the density of the direction sampled at x1. Returns the
// power-heuristic weight against MNEE if the chain is in MNEE's domain (mnee_in_domain), else 1.
// Everything is evaluated on the path itself: no re-solve, so the two strategies partition path
// space exactly as long as the MNEE solver finds every in-domain chain.

fn mnee_bsdf_weight(x1: vec3<f32>, pb_dir: f32, x2_hit: vec3<f32>, si: u32, y: vec3<f32>, nl: vec3<f32>) -> f32 {
    let sc = aux[1u + 2u * si];
    let smat = materials[u32(aux[2u + 2u * si].x)];
    let pl = mnee_plane(x1, y, sc.xyz, sc.w);
    if (!pl.ok) {
        return 1.0;
    }
    let w_hit = normalize(x2_hit - x1);
    let ch = mnee_trace(x1, w_hit, sc.xyz, sc.w, smat.ior);
    if (!ch.ok) {
        return 1.0;
    }
    let jac = mnee_jacobian(x1, w_hit, sc.xyz, sc.w, smat.ior, y, nl);
    if (!mnee_in_domain(jac)) {
        return 1.0;
    }
    let p_m = (1.0 / params.light_area) / jac;
    let p_b = pb_dir * mnee_transmittance(w_hit, ch, sc.xyz, sc.w, smat.ior);
    return mis_power(p_b, p_m);
}
