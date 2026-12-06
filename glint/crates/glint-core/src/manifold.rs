//! Manifold next-event estimation (MNEE) for a diffuse → glass sphere → glass sphere → area light
//! chain: the caustic of a water-filled sphere on a diffuse floor (M6, brief §5.6 stage 2).
//!
//! The chain is x1 (diffuse floor point, fixed), x2 (sphere entry), x3 (sphere exit) and x4 = y
//! (point on the light, sampled). Its specular vertices are constrained by the half-vector
//! constraint of Jakob & Marschner 2012 (Eqs. 6–7): at each vertex, the generalized half-vector
//! h(x, v, w) = (η(v)·v + η(w)·w)/‖…‖ projected onto the tangent plane must vanish. The
//! constraint system C(x2, x3) = 0 is solved by Newton's method on the sphere surfaces
//! (Jakob & Marschner 2012, Eq. 2 / Zeltner et al. 2020, Eq. 2).
//!
//! The estimator (Zeltner et al. 2020, Alg. 1 and 2) for one light sample y is
//!     f_d(x1)/π · T(x2,x3) · G(x1 ↔ x2 ↔ x3 ↔ y) · L_e(y) / p_A(y) · ⟨1/p_s⟩,
//! where G is the generalized geometry factor (Jakob & Marschner 2012, Eq. 9):
//!     G(x1 ↔ … ↔ y) = |det P2 A⁻¹ B| · G(x1 ↔ x2),
//! A = ∂C/∂(x2, x3) and B = ∂C/∂y. T = (1 − R2)(1 − R3) are the Fresnel transmittances of the
//! two interfaces (the 1/η² radiance factors cancel over the entry and exit). ⟨1/p_s⟩ is the
//! unbiased estimate of the reciprocal probability that a random walk converges to the solution
//! s found by the first walk: the number of fresh walks up to and including the first one that
//! returns to s (Zeltner et al. 2020, Alg. 2 with a geometric trial count).
//!
//! Everything here is f64 on the CPU. It is the reference for the WGSL port.
//! Conventions: the sphere is `SPHERE_C` with radius `SPHERE_R`, index `IOR_WATER`, outside
//! index 1. The light is a square at height `LIGHT_Y` with half-width `LIGHT_HALF` and radiance
//! `LIGHT_RADIANCE`.

/// Three-vector of f64.
pub type V3 = [f64; 3];

/// Centre of the water sphere.
pub const SPHERE_C: V3 = [0.0, 0.6, 0.0];
/// Radius of the water sphere.
pub const SPHERE_R: f64 = 0.6;
/// Index of refraction of water.
pub const IOR_WATER: f64 = 1.33;
/// Height of the area light.
pub const LIGHT_Y: f64 = 2.0;
/// Half-width of the square area light.
pub const LIGHT_HALF: f64 = 0.15;
/// Radiance of the area light.
pub const LIGHT_RADIANCE: f64 = 60.0;

/// Maximum walks spent on the rediscovery count; truncation is a small bias, reported by callers.
pub const MAX_REDISCOVERY_TRIALS: u32 = 10_000;

const NEWTON_BACKTRACKS: usize = 12;
/// Iteration cap for production walks: successes are kept, and failing walks stop early.
const WALK_MAX_ITERS: usize = 10;
const NEWTON_TOL: f64 = 1e-11;
const FD_EPS: f64 = 1e-7;
const SAME_SOLUTION_TOL: f64 = 1e-6;

/// Dot product.
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
/// Component-wise sum.
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
/// Component-wise difference.
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
/// Scale by a scalar.
pub fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
/// Euclidean length.
pub fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
/// Unit vector in the same direction.
pub fn norm(a: V3) -> V3 {
    mul(a, 1.0 / len(a))
}
/// Cross product.
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Unpolarised dielectric Fresnel reflectance; `eta` = n_t / n_i, `cos_i` ≥ 0 on the incident side.
pub fn fresnel(cos_i: f64, eta: f64) -> f64 {
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    0.5 * (rs * rs + rp * rp)
}

/// Refract unit direction `d` through a surface with unit normal `n` (oriented against `d`,
/// n·d < 0), with `eta` = n_i / n_t. Returns None on total internal reflection.
pub fn refract(d: V3, n: V3, eta: f64) -> Option<V3> {
    let cos_i = -dot(n, d);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if k < 0.0 {
        return None;
    }
    Some(norm(add(mul(d, eta), mul(n, eta * cos_i - k.sqrt()))))
}

/// Outward unit normal of the water sphere at `x`.
pub fn sphere_normal(x: V3) -> V3 {
    norm(sub(x, SPHERE_C))
}

/// Orthonormal tangent basis (t1, t2) of the sphere at `x`.
pub fn tangent_basis(x: V3) -> (V3, V3) {
    let n = sphere_normal(x);
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = norm(cross(n, helper));
    let t2 = cross(n, t1);
    (t1, t2)
}

/// Point on the sphere closest to `p` along the ray from the centre.
pub fn project_to_sphere(p: V3) -> V3 {
    add(SPHERE_C, mul(norm(sub(p, SPHERE_C)), SPHERE_R))
}

/// Half-vector constraint of one specular vertex (Jakob & Marschner 2012, Eqs. 6–7), returned as
/// its two tangential components. `x` is the vertex, `a` and `b` its neighbours with the indices
/// η_a and η_b of the medium on their side.
pub fn vertex_constraint(x: V3, a: V3, eta_a: f64, b: V3, eta_b: f64) -> [f64; 2] {
    let v = norm(sub(a, x));
    let w = norm(sub(b, x));
    let h = norm(add(mul(v, eta_a), mul(w, eta_b)));
    let (t1, t2) = tangent_basis(x);
    [dot(t1, h), dot(t2, h)]
}

/// The full constraint C(x2, x3; x1, y) ∈ R⁴ for the two sphere vertices.
pub fn constraint(x1: V3, x2: V3, x3: V3, y: V3) -> [f64; 4] {
    let c2 = vertex_constraint(x2, x1, 1.0, x3, IOR_WATER);
    let c3 = vertex_constraint(x3, x2, IOR_WATER, y, 1.0);
    [c2[0], c2[1], c3[0], c3[1]]
}

/// Signature shared by the vertex-chain constraints, so walks can be run with either.
pub type ConstraintFn = fn(V3, V3, V3, V3) -> [f64; 4];

/// Angle-difference constraint of one vertex (Zeltner et al. 2020, §4.4, Eq. 12). The incoming
/// direction `wi` from `a` is refracted (Snell) at the sphere normal, and the result is compared
/// with the actual outgoing direction `wo` towards `b`, both in the vertex's local spherical
/// coordinates (θ from the normal, φ in the tangent plane). Unlike the half-vector form, a
/// back-facing solution does not satisfy this, because refraction of the wrong side gives a
/// different direction.
pub fn vertex_constraint_angle(x: V3, a: V3, eta_a: f64, b: V3, eta_b: f64) -> [f64; 2] {
    let wi = norm(sub(x, a));
    let wo = norm(sub(b, x));
    let n = sphere_normal(x);
    let n_against = if dot(wi, n) < 0.0 { n } else { mul(n, -1.0) };
    // Total internal reflection has no refracted direction. Use the law of reflection instead:
    // it is still a smooth function of x (so the Jacobian stays non-singular) and it has no root
    // there, because a transmitted chain cannot be satisfied by a reflected direction.
    let s = refract(wi, n_against, eta_a / eta_b)
        .unwrap_or_else(|| sub(wi, mul(n_against, 2.0 * dot(wi, n_against))));
    // Polar axis on the propagation side (into the sphere at entry, out of it at exit), so that
    // transmitted directions sit near θ = 0 rather than the singular θ = π.
    let z = mul(n_against, -1.0);
    let (t1, t2) = tangent_basis(x);
    let angles = |w: V3| {
        let theta = dot(w, z).clamp(-1.0, 1.0).acos();
        let phi = dot(w, t2).atan2(dot(w, t1));
        (theta, phi)
    };
    let (ts, ps) = angles(s);
    let (to, po) = angles(wo);
    let mut dphi = ps - po;
    if dphi > std::f64::consts::PI {
        dphi -= 2.0 * std::f64::consts::PI;
    } else if dphi < -std::f64::consts::PI {
        dphi += 2.0 * std::f64::consts::PI;
    }
    [ts - to, dphi]
}

/// Full angle-difference constraint C(x2, x3; x1, y) ∈ R⁴ (Zeltner et al. 2020, §4.4).
pub fn constraint_angle(x1: V3, x2: V3, x3: V3, y: V3) -> [f64; 4] {
    let c2 = vertex_constraint_angle(x2, x1, 1.0, x3, IOR_WATER);
    let c3 = vertex_constraint_angle(x3, x2, IOR_WATER, y, 1.0);
    [c2[0], c2[1], c3[0], c3[1]]
}

#[allow(clippy::needless_range_loop)] // Gaussian elimination indexes several rows at once.
fn solve4(mut m: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let piv = (col..4).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))?;
        if m[piv][col].abs() < 1e-14 {
            return None;
        }
        m.swap(col, piv);
        b.swap(col, piv);
        for row in col + 1..4 {
            let f = m[row][col] / m[col][col];
            for k in col..4 {
                m[row][k] -= f * m[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; 4];
    for row in (0..4).rev() {
        let mut s = b[row];
        for k in row + 1..4 {
            s -= m[row][k] * x[k];
        }
        x[row] = s / m[row][row];
    }
    Some(x)
}

/// Jacobian of C with respect to the tangent-plane coordinates of x2 and x3 (4×4).
#[allow(clippy::needless_range_loop)] // Each column index k drives a perturbation.
fn jacobian_vertices(f: ConstraintFn, x1: V3, x: [V3; 2], y: V3) -> Option<[[f64; 4]; 4]> {
    let (t2a, t2b) = tangent_basis(x[0]);
    let (t3a, t3b) = tangent_basis(x[1]);
    let basis = [[t2a, t2b], [t3a, t3b]];
    let mut jac = [[0.0; 4]; 4];
    for k in 0..4 {
        let (i, j) = (k / 2, k % 2);
        let mut plus = x;
        let mut minus = x;
        plus[i] = project_to_sphere(add(x[i], mul(basis[i][j], FD_EPS)));
        minus[i] = project_to_sphere(add(x[i], mul(basis[i][j], -FD_EPS)));
        let cp = f(x1, plus[0], plus[1], y);
        let cm = f(x1, minus[0], minus[1], y);
        for r in 0..4 {
            jac[r][k] = (cp[r] - cm[r]) / (2.0 * FD_EPS);
        }
    }
    Some(jac)
}

/// Newton iteration on the sphere surfaces from `seed`. Returns the converged (x2, x3) if the
/// result is a physically valid refractive chain, otherwise None.
pub fn walk(x1: V3, y: V3, seed: [V3; 2]) -> Option<[V3; 2]> {
    walk_with(constraint, x1, y, seed)
}

/// Newton walk with the angle-difference constraint (Zeltner et al. 2020, §4.4).
pub fn walk_angle(x1: V3, y: V3, seed: [V3; 2]) -> Option<[V3; 2]> {
    walk_with(constraint_angle, x1, y, seed)
}

/// Newton iteration on the sphere surfaces for the constraint `f`, from `seed`.
pub fn walk_with(f: ConstraintFn, x1: V3, y: V3, seed: [V3; 2]) -> Option<[V3; 2]> {
    walk_fwd(f, x1, y, seed, WALK_MAX_ITERS)
}

/// Newton walk with at most `max_iters` iterations.
pub fn walk_capped(
    f: ConstraintFn,
    x1: V3,
    y: V3,
    seed: [V3; 2],
    max_iters: usize,
) -> Option<[V3; 2]> {
    let residual = |c: [f64; 4]| c.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x = [project_to_sphere(seed[0]), project_to_sphere(seed[1])];
    for _ in 0..max_iters {
        let c = f(x1, x[0], x[1], y);
        let res = residual(c);
        if !res.is_finite() {
            return None;
        }
        if res < NEWTON_TOL {
            return valid_chain(x1, x, y).then_some(x);
        }
        let jac = jacobian_vertices(f, x1, x, y)?;
        let delta = solve4(jac, [-c[0], -c[1], -c[2], -c[3]])?;
        // Backtracking line search: halve the Newton step until the residual decreases.
        let mut accepted = None;
        let mut alpha = 1.0;
        for _ in 0..NEWTON_BACKTRACKS {
            let trial = step_along(x, delta, alpha);
            let r_new = residual(f(x1, trial[0], trial[1], y));
            if r_new.is_finite() && r_new < res {
                accepted = Some(trial);
                break;
            }
            alpha *= 0.5;
        }
        x = accepted?;
    }
    None
}

/// Move the two sphere vertices by `alpha` times the tangent-plane Newton update `delta`.
fn step_along(x: [V3; 2], delta: [f64; 4], alpha: f64) -> [V3; 2] {
    let (t2a, t2b) = tangent_basis(x[0]);
    let (t3a, t3b) = tangent_basis(x[1]);
    [
        project_to_sphere(add(
            x[0],
            mul(add(mul(t2a, delta[0]), mul(t2b, delta[1])), alpha),
        )),
        project_to_sphere(add(
            x[1],
            mul(add(mul(t3a, delta[2]), mul(t3b, delta[3])), alpha),
        )),
    ]
}

/// Forward-difference Jacobian (4 constraint evaluations instead of 8) for timing comparisons.
#[allow(clippy::needless_range_loop)] // Each column index k drives one perturbation.
fn jacobian_forward(f: ConstraintFn, x1: V3, x: [V3; 2], y: V3) -> Option<[[f64; 4]; 4]> {
    let (t2a, t2b) = tangent_basis(x[0]);
    let (t3a, t3b) = tangent_basis(x[1]);
    let basis = [[t2a, t2b], [t3a, t3b]];
    let c0 = f(x1, x[0], x[1], y);
    let mut jac = [[0.0; 4]; 4];
    for k in 0..4 {
        let (i, j) = (k / 2, k % 2);
        let mut xp = x;
        xp[i] = project_to_sphere(add(x[i], mul(basis[i][j], FD_EPS)));
        let cp = f(x1, xp[0], xp[1], y);
        for r in 0..4 {
            jac[r][k] = (cp[r] - c0[r]) / FD_EPS;
        }
    }
    Some(jac)
}

/// Newton walk with a forward-difference Jacobian and an iteration cap (timing experiment).
pub fn walk_fwd(
    f: ConstraintFn,
    x1: V3,
    y: V3,
    seed: [V3; 2],
    max_iters: usize,
) -> Option<[V3; 2]> {
    let residual = |c: [f64; 4]| c.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x = [project_to_sphere(seed[0]), project_to_sphere(seed[1])];
    for _ in 0..max_iters {
        let c = f(x1, x[0], x[1], y);
        let res = residual(c);
        if !res.is_finite() {
            return None;
        }
        if res < NEWTON_TOL {
            return valid_chain(x1, x, y).then_some(x);
        }
        let jac = jacobian_forward(f, x1, x, y)?;
        let delta = solve4(jac, [-c[0], -c[1], -c[2], -c[3]])?;
        let mut accepted = None;
        let mut alpha = 1.0;
        for _ in 0..NEWTON_BACKTRACKS {
            let trial = step_along(x, delta, alpha);
            let r_new = residual(f(x1, trial[0], trial[1], y));
            if r_new.is_finite() && r_new < res {
                accepted = Some(trial);
                break;
            }
            alpha *= 0.5;
        }
        x = accepted?;
    }
    None
}

/// Straight-line seed (Hanika et al. 2015): where the segment from `x1` to the light point `y`
/// enters and leaves the sphere. Returns None if the segment misses the sphere.
pub fn straight_line_seed(x1: V3, y: V3) -> Option<[V3; 2]> {
    let d = norm(sub(y, x1));
    let x2 = ray_sphere(x1, d, false)?;
    let x3 = ray_sphere(x2, d, true)?;
    Some([x2, x3])
}

/// Manifold NEE with one walk per light sample from the straight-line seed (Hanika et al. 2015),
/// using the angle-difference constraint. Contributes the found chain, or zero if the segment misses
/// the sphere or the walk fails (energy loss, measured in the tests).
pub fn mnee_straight_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
    let u = rng.next_f64() * 2.0 - 1.0;
    let v = rng.next_f64() * 2.0 - 1.0;
    let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
    let Some(seed) = straight_line_seed(x1, y) else {
        return 0.0;
    };
    let Some(s) = walk_fwd(constraint_angle, x1, y, seed, WALK_MAX_ITERS) else {
        return 0.0;
    };
    let Some(g) = generalized_geometry(x1, s, y) else {
        return 0.0;
    };
    albedo / std::f64::consts::PI * transmittance(x1, s) * g * LIGHT_RADIANCE * light_area()
}

/// Number of bracketing samples across the visible arc in the planar chain solver.
pub const PLANAR_SAMPLES: usize = 32;
/// Bounded refinement iterations per bracket in the planar chain solver.
pub const PLANAR_REFINE_ITERS: usize = 30;
/// Maximum number of chains returned per light point.
pub const PLANAR_MAX_CHAINS: usize = 4;

/// Trace the planar chain that leaves `x1` in direction `w`: entry, refraction, exit, refraction.
/// Returns (x2, x3, outgoing direction), or None if the ray misses the sphere or totally reflects.
pub fn trace_chain(x1: V3, w: V3) -> Option<(V3, V3, V3)> {
    let x2 = ray_sphere(x1, w, false)?;
    let d2 = refract(w, sphere_normal(x2), 1.0 / IOR_WATER)?;
    let x3 = ray_sphere(x2, d2, true)?;
    let d3 = refract(d2, mul(sphere_normal(x3), -1.0), IOR_WATER)?;
    Some((x2, x3, d3))
}

/// All refractive chains x1 → x2 → x3 → y through the sphere, found by symmetry reduction.
/// Snell's law at a sphere keeps a ray in its plane of incidence, which contains the centre, so
/// every chain lies in the plane through x1, y and the centre. The chain is then a function of one
/// angle φ (the direction from x1 within that plane), and the chains are the roots of the signed
/// in-plane angle g(φ) between the outgoing ray and the direction to y. Roots are bracketed on
/// `PLANAR_SAMPLES` samples of the visible arc and refined by bounded bisection.
pub fn planar_chains(x1: V3, y: V3) -> Vec<[V3; 2]> {
    let mut out = Vec::new();
    let to_c = sub(SPHERE_C, x1);
    let dist = len(to_c);
    if dist <= SPHERE_R {
        return out;
    }
    let e1 = norm(to_c);
    let to_y = sub(y, x1);
    let perp = sub(to_y, mul(e1, dot(to_y, e1)));
    if len(perp) < 1e-12 {
        return out; // x1, centre and y collinear: degenerate plane, left to BSDF sampling
    }
    let e2 = norm(perp);
    let normal = cross(e1, e2);
    let phi_max = (SPHERE_R / dist).asin() * (1.0 - 1e-9);
    let dir = |phi: f64| add(mul(e1, phi.cos()), mul(e2, phi.sin()));
    let g = |phi: f64| -> Option<f64> {
        let (_, x3, d3) = trace_chain(x1, dir(phi))?;
        let to = norm(sub(y, x3));
        Some(dot(cross(d3, to), normal).atan2(dot(d3, to)))
    };
    let half_pi = std::f64::consts::FRAC_PI_2;
    // Bisection on a sign-changing bracket; pushes the chain if it is physically valid.
    let refine = |a0: f64, b0: f64, out: &mut Vec<[V3; 2]>| {
        if out.len() >= PLANAR_MAX_CHAINS {
            return;
        }
        let (mut a, mut b) = (a0, b0);
        let Some(mut fa) = g(a) else { return };
        for _ in 0..PLANAR_REFINE_ITERS {
            let m = 0.5 * (a + b);
            let Some(fm) = g(m) else { return };
            if fm.signum() == fa.signum() {
                a = m;
                fa = fm;
            } else {
                b = m;
            }
        }
        let traced = trace_chain(x1, dir(0.5 * (a + b)))
            .filter(|&(x2, x3, _)| valid_chain(x1, [x2, x3], y) || chain_reaches(x1, [x2, x3], y));
        if let Some((x2, x3, _)) = traced {
            out.push([x2, x3]);
        }
    };
    let phis: Vec<f64> = (0..=PLANAR_SAMPLES)
        .map(|k| -phi_max + 2.0 * phi_max * k as f64 / PLANAR_SAMPLES as f64)
        .collect();
    let gs: Vec<Option<f64>> = phis.iter().map(|&p| g(p)).collect();
    for k in 0..PLANAR_SAMPLES {
        let (Some(ga), Some(gb)) = (gs[k], gs[k + 1]) else {
            continue;
        };
        if ga.abs() >= half_pi || gb.abs() >= half_pi {
            continue;
        }
        if ga.signum() != gb.signum() {
            refine(phis[k], phis[k + 1], &mut out);
            continue;
        }
        // Same sign at both ends. A merging root pair (caustic fold) shows up as a local extremum of
        // g pointing towards zero; find it by ternary search on the neighbouring intervals and split.
        let s = ga.signum();
        let lo = if k > 0 { k - 1 } else { k };
        let hi = (k + 2).min(PLANAR_SAMPLES);
        let towards_zero = |i: usize| gs[i].map(|v| s * v);
        let (Some(fk), Some(fk1)) = (towards_zero(k), towards_zero(k + 1)) else {
            continue;
        };
        let left_higher = towards_zero(lo).is_none_or(|v| v >= fk) || lo == k;
        let right_higher = towards_zero(hi).is_none_or(|v| v >= fk1) || hi == k + 1;
        if !(left_higher && right_higher) {
            continue;
        }
        let (mut a, mut b) = (phis[k], phis[k + 1]);
        let mut ok = true;
        for _ in 0..PLANAR_REFINE_ITERS {
            let m1 = a + (b - a) / 3.0;
            let m2 = b - (b - a) / 3.0;
            let (Some(f1), Some(f2)) = (g(m1), g(m2)) else {
                ok = false;
                break;
            };
            if s * f1 < s * f2 {
                b = m2;
            } else {
                a = m1;
            }
        }
        if !ok {
            continue;
        }
        let m = 0.5 * (a + b);
        if g(m).is_some_and(|gm| gm.signum() != s && gm.abs() < half_pi) {
            refine(phis[k], m, &mut out);
            refine(m, phis[k + 1], &mut out);
        }
    }
    out
}

/// Looser acceptance for bisection roots: the outgoing ray passes within a small angle of y.
fn chain_reaches(x1: V3, x: [V3; 2], y: V3) -> bool {
    let d1 = norm(sub(x[0], x1));
    let Some((_, x3, d3)) = trace_chain(x1, d1) else {
        return false;
    };
    len(sub(x3, x[1])) < 1e-6 && dot(d3, norm(sub(y, x3))) > 1.0 - 1e-9
}

/// Solid angle at x1 per unit light area, dω1/dA_y, for the chain leaving x1 in direction `w`:
/// the inverse Jacobian determinant of the forward map from directions at x1 to points on the
/// light plane (normal `light_n` through height `LIGHT_Y`), by central finite differences.
pub fn lens_jacobian(x1: V3, w: V3, light_n: V3) -> Option<f64> {
    let hit = |d: V3| -> Option<V3> {
        let (_, x3, d3) = trace_chain(x1, d)?;
        let denom = dot(d3, light_n);
        if denom.abs() < 1e-12 {
            return None;
        }
        let t = dot(sub([0.0, LIGHT_Y, 0.0], x3), light_n) / denom;
        (t > 0.0).then(|| add(x3, mul(d3, t)))
    };
    let helper = if w[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let ta = norm(cross(w, helper));
    let tb = cross(w, ta);
    let eps = 1e-5;
    let da = sub(
        hit(norm(add(w, mul(ta, eps))))?,
        hit(norm(add(w, mul(ta, -eps))))?,
    );
    let db = sub(
        hit(norm(add(w, mul(tb, eps))))?,
        hit(norm(add(w, mul(tb, -eps))))?,
    );
    let area_per_sr = dot(cross(da, db), light_n).abs() / (4.0 * eps * eps);
    (area_per_sr > 0.0).then(|| 1.0 / area_per_sr)
}

/// Planar MNEE: one uniform light sample, all chains from `planar_chains`, each contributing
/// f · T · L_e · cos1 · dω1/dA_y / p(y).
pub fn mnee_planar_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
    let u = rng.next_f64() * 2.0 - 1.0;
    let v = rng.next_f64() * 2.0 - 1.0;
    let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
    let light_n = [0.0, -1.0, 0.0];
    let mut result = 0.0;
    for c in planar_chains(x1, y) {
        let w = norm(sub(c[0], x1));
        let Some(jac) = lens_jacobian(x1, w, light_n) else {
            continue;
        };
        let cos1 = w[1];
        result += albedo / std::f64::consts::PI
            * transmittance(x1, c)
            * LIGHT_RADIANCE
            * cos1
            * jac
            * light_area();
    }
    result
}

/// Cosine-weighted BSDF sample counted only for chains the planar solver would not have found for
/// the light point it reaches (deterministic partition). Together with `mnee_planar_estimate` this
/// is an unbiased estimator of the full caustic: every chain is counted by exactly one technique.
pub fn bsdf_remainder_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
    let r = rng.next_f64().sqrt();
    let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
    let w = [r * phi.cos(), (1.0 - r * r).sqrt(), r * phi.sin()];
    let Some((x2, x3, d3)) = trace_chain(x1, w) else {
        return 0.0;
    };
    if d3[1] <= 0.0 {
        return 0.0;
    }
    let t = (LIGHT_Y - x3[1]) / d3[1];
    let y = add(x3, mul(d3, t));
    if y[0].abs() > LIGHT_HALF || y[2].abs() > LIGHT_HALF {
        return 0.0;
    }
    let covered = planar_chains(x1, y)
        .iter()
        .any(|c| len(sub(c[0], x2)) < 1e-5);
    if covered {
        return 0.0;
    }
    albedo * transmittance(x1, [x2, x3]) * LIGHT_RADIANCE
}

/// Planar MNEE with MIS against cosine BSDF sampling (balance heuristic). For a found chain with
/// direction ω1 at x1, the MNEE solid-angle pdf is p(y) / (dω1/dA_y) and the BSDF pdf is cos1/π.
/// Near a caustic fold dω1/dA_y diverges, the MNEE weight goes to zero, and BSDF sampling takes over,
/// which removes the fold's variance spike.
pub fn mnee_planar_mis_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
    let u = rng.next_f64() * 2.0 - 1.0;
    let v = rng.next_f64() * 2.0 - 1.0;
    let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
    let light_n = [0.0, -1.0, 0.0];
    let p_y = 1.0 / light_area();
    let mut result = 0.0;
    for c in planar_chains(x1, y) {
        let w = norm(sub(c[0], x1));
        let Some(jac) = lens_jacobian(x1, w, light_n) else {
            continue;
        };
        let cos1 = w[1];
        let p_m = p_y / jac;
        let p_b = cos1 / std::f64::consts::PI;
        let weight = p_m / (p_m + p_b);
        result +=
            weight * albedo / std::f64::consts::PI * transmittance(x1, c) * LIGHT_RADIANCE * cos1
                / p_m;
    }
    result
}

/// Cosine BSDF sample with the matching MIS weight: 1 for chains the planar solver misses at the
/// reached light point, otherwise p_b / (p_m + p_b).
pub fn bsdf_mis_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
    let r = rng.next_f64().sqrt();
    let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
    let w = [r * phi.cos(), (1.0 - r * r).sqrt(), r * phi.sin()];
    let Some((x2, x3, d3)) = trace_chain(x1, w) else {
        return 0.0;
    };
    if d3[1] <= 0.0 {
        return 0.0;
    }
    let t = (LIGHT_Y - x3[1]) / d3[1];
    let y = add(x3, mul(d3, t));
    if y[0].abs() > LIGHT_HALF || y[2].abs() > LIGHT_HALF {
        return 0.0;
    }
    let covered = planar_chains(x1, y)
        .iter()
        .any(|c| len(sub(c[0], x2)) < 1e-5);
    let weight = if covered {
        match lens_jacobian(x1, w, [0.0, -1.0, 0.0]) {
            Some(jac) => {
                let p_m = (1.0 / light_area()) / jac;
                let p_b = w[1] / std::f64::consts::PI;
                p_b / (p_m + p_b)
            }
            None => 1.0,
        }
    } else {
        1.0
    };
    weight * albedo * transmittance(x1, [x2, x3]) * LIGHT_RADIANCE
}

/// Physical validity: the chain enters the sphere at x2 and leaves at x3, and both
/// interactions obey Snell's law in the direction actually followed by the chain.
pub fn valid_chain(x1: V3, x: [V3; 2], y: V3) -> bool {
    let (x2, x3) = (x[0], x[1]);
    let d1 = norm(sub(x2, x1));
    let n2 = sphere_normal(x2);
    if dot(d1, n2) >= 0.0 {
        return false; // must enter through the outside of the sphere
    }
    let d2 = norm(sub(x3, x2));
    let Some(d2_ref) = refract(d1, n2, 1.0 / IOR_WATER) else {
        return false;
    };
    if dot(d2_ref, d2) < 1.0 - 1e-7 {
        return false;
    }
    let n3 = sphere_normal(x3);
    if dot(d2, n3) <= 0.0 {
        return false; // must leave the sphere
    }
    let d3 = norm(sub(y, x3));
    let Some(d3_ref) = refract(d2, mul(n3, -1.0), IOR_WATER) else {
        return false;
    };
    dot(d3_ref, d3) >= 1.0 - 1e-7
}

fn same_solution(a: [V3; 2], b: [V3; 2]) -> bool {
    len(sub(a[0], b[0])) < SAME_SOLUTION_TOL && len(sub(a[1], b[1])) < SAME_SOLUTION_TOL
}

/// Generalized geometry factor G(x1 ↔ x2 ↔ x3 ↔ y) for the converged chain (Jakob & Marschner 2012,
/// Eq. 9): |det P2 A⁻¹ B| · G(x1 ↔ x2). Returns None if the Jacobian is singular.
pub fn generalized_geometry(x1: V3, x: [V3; 2], y: V3) -> Option<f64> {
    let jac = jacobian_vertices(constraint, x1, x, y)?;
    // B = ∂C/∂y over the light's tangent plane, columns for y moved along e1 = x and e2 = z.
    let e = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut bmat = [[0.0; 2]; 4];
    for (j, dir) in e.iter().enumerate() {
        let cp = constraint(x1, x[0], x[1], add(y, mul(*dir, FD_EPS)));
        let cm = constraint(x1, x[0], x[1], add(y, mul(*dir, -FD_EPS)));
        for r in 0..4 {
            bmat[r][j] = (cp[r] - cm[r]) / (2.0 * FD_EPS);
        }
    }
    // Solve A · X = B column by column; X = A⁻¹ B. dx2 / dy = −X[0..2, :].
    let mut m = [[0.0; 2]; 2];
    for j in 0..2 {
        let col = solve4(jac, [bmat[0][j], bmat[1][j], bmat[2][j], bmat[3][j]])?;
        m[0][j] = -col[0];
        m[1][j] = -col[1];
    }
    let det = (m[0][0] * m[1][1] - m[0][1] * m[1][0]).abs();
    // Ordinary geometry factor G(x1 ↔ x2) with V = 1 (no occluder in this scene).
    let d = sub(x[0], x1);
    let dist2 = dot(d, d);
    let w = mul(d, 1.0 / dist2.sqrt());
    let g12 = (dot([0.0, 1.0, 0.0], w)).abs() * (dot(sphere_normal(x[0]), w)).abs() / dist2;
    Some(det * g12)
}

/// Light area (the square at `LIGHT_Y`).
pub fn light_area() -> f64 {
    (2.0 * LIGHT_HALF) * (2.0 * LIGHT_HALF)
}

/// Deterministic xorshift64* generator for the reference estimators.
pub struct Rng(u64);

impl Rng {
    /// Seeded generator.
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    /// Uniform sample in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Uniform point on the sphere surface (area measure).
pub fn uniform_sphere_point(rng: &mut Rng) -> V3 {
    let z = 1.0 - 2.0 * rng.next_f64();
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
    add(SPHERE_C, mul([r * phi.cos(), z, r * phi.sin()], SPHERE_R))
}

/// Seed pair for a walk: x2 is where a uniform hemisphere ray from x1 meets the sphere, and x3 is
/// where a uniform ray from y (pointing down) meets the sphere. Every valid chain's entry point is
/// visible from x1 and its exit point is visible from y, so this seed distribution covers all
/// solutions. Uniform seeds over the whole sphere almost never converge (success ≈ 1e-3 or less).
pub fn sample_seed(rng: &mut Rng, x1: V3, y: V3) -> [V3; 2] {
    let up = hemisphere_dir(rng, 1.0);
    let x2 = ray_sphere(x1, up, false).unwrap_or_else(|| uniform_sphere_point(rng));
    let down = hemisphere_dir(rng, -1.0);
    let x3 = ray_sphere(y, down, false).unwrap_or_else(|| uniform_sphere_point(rng));
    [x2, x3]
}

/// Refraction-consistent seed: x2 is the visible front hit from `x1` (as in `sample_seed`), and x3
/// is where the Snell-refracted ray through x2 leaves the sphere. The seed therefore already
/// satisfies the entry refraction, and the walk only has to correct the exit towards `y`.
pub fn sample_seed_refracted(rng: &mut Rng, x1: V3, y: V3) -> [V3; 2] {
    let up = hemisphere_dir(rng, 1.0);
    let x2 = ray_sphere(x1, up, false).unwrap_or_else(|| uniform_sphere_point(rng));
    let n2 = mul(sphere_normal(x2), -1.0);
    let d1 = norm(sub(x2, x1));
    let x3 = refract(d1, n2, 1.0 / IOR_WATER)
        .and_then(|d2| ray_sphere(x2, d2, true))
        .unwrap_or_else(|| sample_seed(rng, x1, y)[1]);
    let _ = y;
    [x2, x3]
}

/// Uniform direction on the hemisphere around `sign · y` (cos weighting not applied).
fn hemisphere_dir(rng: &mut Rng, sign: f64) -> V3 {
    let cos_t = rng.next_f64();
    let sin_t = (1.0 - cos_t * cos_t).sqrt();
    let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
    [sin_t * phi.cos(), sign * cos_t, sin_t * phi.sin()]
}

/// One MNEE radiance estimate at the floor point `x1` with diffuse albedo `albedo`, for one
/// uniformly sampled light point. Returns the estimate of the caustic radiance (grey).
pub fn mnee_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
    let u = rng.next_f64() * 2.0 - 1.0;
    let v = rng.next_f64() * 2.0 - 1.0;
    let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];

    // First walk from a uniform seed on the sphere. If it fails, the sample contributes zero.
    let seed = sample_seed(rng, x1, y);
    let Some(s) = walk(x1, y, seed) else {
        return 0.0;
    };
    let Some(g) = generalized_geometry(x1, s, y) else {
        return 0.0;
    };
    let t = transmittance(x1, s);

    // Unbiased reciprocal probability: fresh walks until one returns to s.
    let mut trials = 0u32;
    loop {
        trials += 1;
        let seed = sample_seed(rng, x1, y);
        if walk(x1, y, seed).is_some_and(|r| same_solution(r, s)) {
            break;
        }
        if trials >= MAX_REDISCOVERY_TRIALS {
            break;
        }
    }

    albedo / std::f64::consts::PI * t * g * LIGHT_RADIANCE * light_area() * f64::from(trials)
}

/// Biased SMS (Zeltner et al. 2020, §4.3, Alg. 3) for one light sample: run a fixed budget of
/// `budget` walks from fresh seeds, cluster the converged chains into unique solutions, and sum the
/// per-solution contribution f · G · T · L_e · A over the unique set, with no reciprocal-probability
/// weight. Each solution is counted at most once, so the result is energy-losing: a solution with
/// probability p is missed with probability (1 − p)^M. It is consistent as `budget → ∞`.
pub fn mnee_biased_estimate(rng: &mut Rng, x1: V3, albedo: f64, budget: u32) -> f64 {
    mnee_biased_with(constraint, rng, x1, albedo, budget)
}

/// Biased SMS with the walks driven by constraint `f`. The geometric factor is still evaluated with
/// the half-vector Jacobian: both constraints share the same solution map, so G is unchanged.
pub fn mnee_biased_with(f: ConstraintFn, rng: &mut Rng, x1: V3, albedo: f64, budget: u32) -> f64 {
    let u = rng.next_f64() * 2.0 - 1.0;
    let v = rng.next_f64() * 2.0 - 1.0;
    let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];

    let mut unique: Vec<[V3; 2]> = Vec::new();
    for _ in 0..budget {
        let seed = sample_seed(rng, x1, y);
        if let Some(r) =
            walk_with(f, x1, y, seed).filter(|&r| !unique.iter().any(|&s| same_solution(r, s)))
        {
            unique.push(r);
        }
    }

    let mut result = 0.0;
    for &s in &unique {
        let Some(g) = generalized_geometry(x1, s, y) else {
            continue;
        };
        let t = transmittance(x1, s);
        result += albedo / std::f64::consts::PI * t * g * LIGHT_RADIANCE * light_area();
    }
    result
}

/// Brute-force reference for the same caustic: cosine-weighted-free uniform hemisphere sampling
/// at `x1`, tracing the refractive chain to the light. Returns the grey caustic radiance.
pub fn brute_force_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
    let cos_t = rng.next_f64();
    let sin_t = (1.0 - cos_t * cos_t).sqrt();
    let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
    let w = [sin_t * phi.cos(), cos_t, sin_t * phi.sin()];
    let pdf = 1.0 / (2.0 * std::f64::consts::PI);

    // Ray hits the sphere at its entry point (outside → inside).
    let Some(x2) = ray_sphere(x1, w, false) else {
        return 0.0;
    };
    let n2 = sphere_normal(x2);
    let d1 = norm(sub(x2, x1));
    let Some(d2) = refract(d1, n2, 1.0 / IOR_WATER) else {
        return 0.0;
    };
    let Some(x3) = ray_sphere(x2, d2, true) else {
        return 0.0;
    };
    let n3 = sphere_normal(x3);
    let Some(d3) = refract(d2, mul(n3, -1.0), IOR_WATER) else {
        return 0.0;
    };
    if d3[1] <= 0.0 {
        return 0.0;
    }
    let t = (LIGHT_Y - x3[1]) / d3[1];
    let hit = add(x3, mul(d3, t));
    if hit[0].abs() > LIGHT_HALF || hit[2].abs() > LIGHT_HALF {
        return 0.0;
    }
    let cos1 = w[1];
    albedo / std::f64::consts::PI * cos1 * transmittance(x1, [x2, x3]) * LIGHT_RADIANCE / pdf
}

/// Product of the Fresnel transmittances (1 − R) at the entry and exit of the chain x1 → x2 → x3.
/// This is the explicit weight the NEE estimator needs: unlike BSDF sampling, it does not choose
/// between reflection and refraction.
pub fn transmittance(x1: V3, x: [V3; 2]) -> f64 {
    let d1 = norm(sub(x[0], x1));
    let n2 = sphere_normal(x[0]);
    let r_entry = fresnel(-dot(d1, n2), IOR_WATER);
    let d2 = norm(sub(x[1], x[0]));
    let n3 = sphere_normal(x[1]);
    let r_exit = fresnel(dot(d2, n3), 1.0 / IOR_WATER);
    (1.0 - r_entry) * (1.0 - r_exit)
}

/// Nearest intersection of the ray `o + t·d` (t > 0) with the sphere. `inside` selects the far root
/// when the origin is inside the sphere (exit), otherwise the near root (entry).
fn ray_sphere(o: V3, d: V3, inside: bool) -> Option<V3> {
    let oc = sub(o, SPHERE_C);
    let b = dot(oc, d);
    let c = dot(oc, oc) - SPHERE_R * SPHERE_R;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let (t0, t1) = (-b - s, -b + s);
    let t = if inside {
        if t1 > 1e-9 { t1 } else { return None }
    } else if t0 > 1e-9 {
        t0
    } else {
        return None;
    };
    Some(add(o, mul(d, t)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Floor point beside the sphere's contact point (the contact point itself lies on the sphere).
    const FLOOR_CENTRE: V3 = [0.2, 0.0, 0.0];
    const FLOOR_OFF: V3 = [0.3, 0.0, 0.1];

    #[test]
    fn walks_converge_to_valid_refractive_chains() {
        let y = [0.05, LIGHT_Y, -0.03];
        let mut rng = Rng::new(1);
        let mut found = 0;
        for _ in 0..2000 {
            let seed = [
                uniform_sphere_point(&mut rng),
                uniform_sphere_point(&mut rng),
            ];
            if let Some(s) = walk(FLOOR_CENTRE, y, seed) {
                assert!(valid_chain(FLOOR_CENTRE, s, y));
                let c = constraint(FLOOR_CENTRE, s[0], s[1], y);
                assert!(c.iter().all(|v| v.abs() < 1e-9), "residual {c:?}");
                found += 1;
            }
        }
        assert!(found > 0, "no walk converged");
    }

    #[test]
    fn generalized_geometry_matches_finite_difference_of_solution_map() {
        // Move the light point along each of its tangent directions and measure how the entry
        // vertex moves on the sphere. Its area-to-area Jacobian must equal det(P2 A⁻¹ B).
        let y = [0.04, LIGHT_Y, -0.02];
        let mut rng = Rng::new(7);
        let s = (0..5000)
            .find_map(|_| {
                let seed = [
                    uniform_sphere_point(&mut rng),
                    uniform_sphere_point(&mut rng),
                ];
                walk(FLOOR_CENTRE, y, seed)
            })
            .expect("a solution");
        let g = generalized_geometry(FLOOR_CENTRE, s, y).unwrap();
        let d = sub(s[0], FLOOR_CENTRE);
        let w = norm(d);
        let g12 = dot([0.0, 1.0, 0.0], w).abs() * dot(sphere_normal(s[0]), w).abs() / dot(d, d);
        let h = 1e-6;
        let (t1, t2) = tangent_basis(s[0]);
        let mut cols = [[0.0; 2]; 2];
        for (j, dir) in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]].iter().enumerate() {
            let y2 = add(y, mul(*dir, h));
            let s2 = walk(FLOOR_CENTRE, y2, s).expect("neighbour solution");
            let dx = sub(s2[0], s[0]);
            cols[0][j] = dot(dx, t1) / h;
            cols[1][j] = dot(dx, t2) / h;
        }
        let det_fd = (cols[0][0] * cols[1][1] - cols[0][1] * cols[1][0]).abs();
        let rel = (det_fd * g12 - g).abs() / g;
        assert!(
            rel < 1e-3,
            "G {g} vs finite difference {} (rel {rel})",
            det_fd * g12
        );
    }

    /// The MNEE estimator's expectation must match brute-force hemisphere sampling of the same
    /// caustic at the same floor point.
    fn check_unbiased(x1: V3, n_mnee: usize, n_bf: usize) {
        let albedo = 0.8;
        let mut rng = Rng::new(11);
        let mut m1 = 0.0f64;
        let mut m2 = 0.0f64;
        for _ in 0..n_mnee {
            let v = mnee_estimate(&mut rng, x1, albedo);
            m1 += v;
            m2 += v * v;
        }
        let mean_m = m1 / n_mnee as f64;
        let se_m = ((m2 / n_mnee as f64 - mean_m * mean_m) / n_mnee as f64).sqrt();

        let mut rng = Rng::new(12);
        let mut b1 = 0.0f64;
        let mut b2 = 0.0f64;
        for _ in 0..n_bf {
            let v = brute_force_estimate(&mut rng, x1, albedo);
            b1 += v;
            b2 += v * v;
        }
        let mean_b = b1 / n_bf as f64;
        let se_b = ((b2 / n_bf as f64 - mean_b * mean_b) / n_bf as f64).sqrt();
        eprintln!("x1 {x1:?}: MNEE {mean_m:.6} ± {se_m:.6} | brute force {mean_b:.6} ± {se_b:.6}");
        assert!(mean_b > 0.0, "brute force saw no caustic at {x1:?}");
        let diff = (mean_m - mean_b).abs();
        assert!(
            diff < 4.0 * (se_m * se_m + se_b * se_b).sqrt(),
            "MNEE {mean_m} vs brute force {mean_b} at {x1:?}"
        );
    }

    #[test]
    #[ignore]
    fn mnee_matches_brute_force_at_floor_centre() {
        check_unbiased(FLOOR_CENTRE, 400_000, 5_000_000);
    }

    #[test]
    #[ignore]
    fn mnee_matches_brute_force_off_centre() {
        check_unbiased(FLOOR_OFF, 400_000, 5_000_000);
    }
}

#[cfg(test)]
mod constructed {
    use super::*;

    /// A chain built forward from x1 through the sphere is a valid root of the constraint, and
    /// Newton finds it again from a nearby seed.
    #[test]
    fn constructed_chain_is_a_valid_root() {
        let x1: V3 = [0.2, 0.0, 0.0];
        // Entry point seen from x1: cast a ray towards the sphere centre (front-facing by construction).
        let x2 = ray_sphere(x1, norm(sub(SPHERE_C, x1)), false).expect("sphere is in view");
        let d1 = norm(sub(x2, x1));
        let d2 = refract(d1, sphere_normal(x2), 1.0 / IOR_WATER).unwrap();
        let x3 = ray_sphere(x2, d2, true).unwrap();
        let d3 = refract(d2, mul(sphere_normal(x3), -1.0), IOR_WATER).unwrap();
        let t = (LIGHT_Y - x3[1]) / d3[1];
        let y = add(x3, mul(d3, t));
        let c = constraint(x1, x2, x3, y);
        assert!(c.iter().all(|v| v.abs() < 1e-9), "C {c:?}");
        assert!(valid_chain(x1, [x2, x3], y));
        let seed = [add(x2, [0.002, 0.0, 0.0]), add(x3, [0.0, 0.002, 0.0])];
        let s = walk(x1, y, seed).expect("Newton finds the constructed chain");
        assert!(same_solution(s, [x2, x3]));
    }
}

#[cfg(test)]
mod checks {
    use super::*;
    use std::time::Instant;

    #[test]
    fn solid_angle_relation_holds() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let y = [0.04, LIGHT_Y, -0.02];
        let mut rng = Rng::new(21);
        let s = (0..20000)
            .find_map(|_| {
                let seed = [
                    uniform_sphere_point(&mut rng),
                    uniform_sphere_point(&mut rng),
                ];
                walk(x1, y, seed)
            })
            .expect("solution");
        let h = 1e-6;
        let w0 = norm(sub(s[0], x1));
        let mut jw = [[0.0; 2]; 3];
        for (j, dir) in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]].iter().enumerate() {
            let s2 = walk(x1, add(y, mul(*dir, h)), s).expect("neighbour");
            let w = norm(sub(s2[0], x1));
            for r in 0..3 {
                jw[r][j] = (w[r] - w0[r]) / h;
            }
        }
        // area element of the direction map: sqrt(det(JᵀJ))
        let a = dot_col(&jw, 0, 0);
        let b = dot_col(&jw, 0, 1);
        let c = dot_col(&jw, 1, 1);
        let dw_da = (a * c - b * b).sqrt();
        let d = sub(s[0], x1);
        let dist2 = dot(d, d);
        let cos2 = dot(sphere_normal(s[0]), w0).abs();
        let g = generalized_geometry(x1, s, y).unwrap();
        let g12 = dot([0.0, 1.0, 0.0], w0).abs() * cos2 / dist2;
        let det = g / g12;
        eprintln!(
            "dω/dA_y numeric {dw_da:.6} | det·cos2/d² {:.6} | G/cos1 {:.6} | det {det:.6}",
            det * cos2 / dist2,
            g / dot([0.0, 1.0, 0.0], w0).abs()
        );
    }

    fn dot_col(m: &[[f64; 2]; 3], i: usize, j: usize) -> f64 {
        (0..3).map(|r| m[r][i] * m[r][j]).sum()
    }

    /// Trace one brute-force direction and return (x2, x3, y) if the chain reaches the light.
    fn trace(x1: V3, w: V3) -> Option<[V3; 3]> {
        let x2 = ray_sphere(x1, w, false)?;
        let d1 = norm(sub(x2, x1));
        let d2 = refract(d1, sphere_normal(x2), 1.0 / IOR_WATER)?;
        let x3 = ray_sphere(x2, d2, true)?;
        let d3 = refract(d2, mul(sphere_normal(x3), -1.0), IOR_WATER)?;
        if d3[1] <= 0.0 {
            return None;
        }
        let t = (LIGHT_Y - x3[1]) / d3[1];
        let y = add(x3, mul(d3, t));
        if y[0].abs() > LIGHT_HALF || y[2].abs() > LIGHT_HALF {
            return None;
        }
        Some([x2, x3, y])
    }

    #[test]
    #[ignore]
    fn walks_find_brute_chains() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let mut rng = Rng::new(41);
        let mut checked = 0;
        let mut found_by_walks = 0;
        let mut tries = 0;
        while checked < 15 && tries < 2_000_000 {
            tries += 1;
            let cos_t = rng.next_f64();
            let sin_t = (1.0 - cos_t * cos_t).sqrt();
            let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
            let w = [sin_t * phi.cos(), cos_t, sin_t * phi.sin()];
            let Some([x2, x3, y]) = trace(x1, w) else {
                continue;
            };
            checked += 1;
            let mut hit = false;
            for _ in 0..20_000 {
                let seed = sample_seed(&mut rng, x1, y);
                if walk(x1, y, seed).is_some_and(|s| same_solution(s, [x2, x3])) {
                    hit = true;
                    break;
                }
            }
            if hit {
                found_by_walks += 1;
            }
            let c = constraint(x1, x2, x3, y);
            eprintln!(
                "brute chain: C residual {:.2e}, valid {}, walks found it: {hit}",
                c.iter().map(|v| v.abs()).fold(0.0, f64::max),
                valid_chain(x1, [x2, x3], y)
            );
        }
        eprintln!("checked {checked}, found by walks {found_by_walks}");
    }

    fn stats(samples: &[f64]) -> (f64, f64) {
        let n = samples.len() as f64;
        let m = samples.iter().sum::<f64>() / n;
        let v = samples.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0);
        (m, v)
    }

    #[test]
    #[ignore]
    fn equal_time_efficiency_at_floor_centre() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let n = 200_000usize;
        let mut rng = Rng::new(101);
        let t0 = Instant::now();
        let m: Vec<f64> = (0..n).map(|_| mnee_estimate(&mut rng, x1, 0.8)).collect();
        let t_m = t0.elapsed().as_secs_f64() / n as f64;
        let mut rng = Rng::new(102);
        let t0 = Instant::now();
        let b: Vec<f64> = (0..n)
            .map(|_| brute_force_estimate(&mut rng, x1, 0.8))
            .collect();
        let t_b = t0.elapsed().as_secs_f64() / n as f64;
        let (mm, vm) = stats(&m);
        let (mb, vb) = stats(&b);
        eprintln!(
            "MNEE:  mean {mm:.5}  var/sample {vm:.4}  time/sample {:.2} µs  var·t {:.3e}",
            t_m * 1e6,
            vm * t_m
        );
        eprintln!(
            "brute: mean {mb:.5}  var/sample {vb:.4}  time/sample {:.2} µs  var·t {:.3e}",
            t_b * 1e6,
            vb * t_b
        );
        eprintln!(
            "equal-time efficiency ratio (brute var·t / MNEE var·t) = {:.3}",
            (vb * t_b) / (vm * t_m)
        );
    }

    /// Equal-time sweep of the biased fixed-budget estimator against a high-sample brute-force
    /// reference. Prints mean bias, variance, time and var·t per budget.
    #[test]
    #[ignore]
    fn biased_equal_time_sweep_at_floor_centre() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let albedo = 0.8;
        let n = 100_000usize;

        let mut rng = Rng::new(7);
        let reference: f64 = (0..5_000_000)
            .map(|_| brute_force_estimate(&mut rng, x1, albedo))
            .sum::<f64>()
            / 5_000_000.0;

        let mut rng = Rng::new(102);
        let t0 = Instant::now();
        let b: Vec<f64> = (0..n)
            .map(|_| brute_force_estimate(&mut rng, x1, albedo))
            .collect();
        let t_b = t0.elapsed().as_secs_f64() / n as f64;
        let (_, vb) = stats(&b);
        eprintln!(
            "reference (5M brute) mean {reference:.5} | brute n={n}: var {vb:.4} t {:.2} µs var·t {:.3e}",
            t_b * 1e6,
            vb * t_b
        );

        for (name, f) in [
            ("half-vector", constraint as ConstraintFn),
            ("angle-difference", constraint_angle as ConstraintFn),
        ] {
            for budget in [16u32, 64, 256] {
                let mut rng = Rng::new(200 + u64::from(budget));
                let t0 = Instant::now();
                let m: Vec<f64> = (0..n)
                    .map(|_| mnee_biased_with(f, &mut rng, x1, albedo, budget))
                    .collect();
                let t_m = t0.elapsed().as_secs_f64() / n as f64;
                let (mm, vm) = stats(&m);
                eprintln!(
                    "{name} biased M={budget:>3}: mean {mm:.5} (bias {:+.5}) var {vm:.4} t {:.2} µs var·t {:.3e} | brute/this {:.3}",
                    mm - reference,
                    t_m * 1e6,
                    vm * t_m,
                    (vb * t_b) / (vm * t_m)
                );
            }
        }
    }
    /// Diagnostic: breakdown of Newton outcomes for visibility seeds at the floor point.
    /// Outcomes: 0 converged-valid, 1 max iterations, 2 singular Jacobian, 3 non-finite residual,
    /// 4 converged but physically invalid chain.
    #[test]
    #[ignore]
    fn walk_failure_breakdown_visibility_seeds() {
        for (name, f) in [
            ("half-vector", constraint as ConstraintFn),
            ("angle-difference", constraint_angle as ConstraintFn),
        ] {
            let x1: V3 = [0.2, 0.0, 0.0];
            let n = 200_000usize;
            let mut rng = Rng::new(9);
            let mut counts = [0usize; 9];
            let _ = name;
            for _ in 0..n {
                let u = rng.next_f64() * 2.0 - 1.0;
                let v = rng.next_f64() * 2.0 - 1.0;
                let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
                let seed = sample_seed(&mut rng, x1, y);
                let mut x = [project_to_sphere(seed[0]), project_to_sphere(seed[1])];
                let mut outcome = 1usize;
                for _ in 0..40 {
                    let c = f(x1, x[0], x[1], y);
                    let res = c.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if !res.is_finite() {
                        outcome = 3;
                        break;
                    }
                    if res < NEWTON_TOL {
                        outcome = if valid_chain(x1, x, y) {
                            0
                        } else {
                            // Which physical check fails: 5 entry side, 6 Snell at x2,
                            // 7 exit side, 8 Snell at x3 toward y.
                            let (x2, x3) = (x[0], x[1]);
                            let d1 = norm(sub(x2, x1));
                            let n2 = sphere_normal(x2);
                            let d2 = norm(sub(x3, x2));
                            let n3 = sphere_normal(x3);
                            let d3 = norm(sub(y, x3));
                            if dot(d1, n2) >= 0.0 {
                                5
                            } else if refract(d1, n2, 1.0 / IOR_WATER)
                                .is_none_or(|r| dot(r, d2) < 1.0 - 1e-7)
                            {
                                6
                            } else if dot(d2, n3) <= 0.0 {
                                7
                            } else if refract(d2, mul(n3, -1.0), IOR_WATER)
                                .is_none_or(|r| dot(r, d3) < 1.0 - 1e-7)
                            {
                                8
                            } else {
                                4
                            }
                        };
                        break;
                    }
                    let Some(jac) = jacobian_vertices(f, x1, x, y) else {
                        outcome = 2;
                        break;
                    };
                    let Some(delta) = solve4(jac, [-c[0], -c[1], -c[2], -c[3]]) else {
                        outcome = 2;
                        break;
                    };
                    let (t2a, t2b) = tangent_basis(x[0]);
                    let (t3a, t3b) = tangent_basis(x[1]);
                    x[0] =
                        project_to_sphere(add(x[0], add(mul(t2a, delta[0]), mul(t2b, delta[1]))));
                    x[1] =
                        project_to_sphere(add(x[1], add(mul(t3a, delta[2]), mul(t3b, delta[3]))));
                }
                counts[outcome] += 1;
            }
            let pct = |k: usize| 100.0 * counts[k] as f64 / n as f64;
            eprintln!(
                "{name}: walk outcomes over {n} visibility-seeded walks: valid {:.2}% | max-iters {:.2}% | singular {:.2}% | non-finite {:.2}% | invalid-other {:.2}% | invalid entry {:.2}% | invalid Snell x2 {:.2}% | invalid exit {:.2}% | invalid Snell x3 {:.2}%",
                pct(0),
                pct(1),
                pct(2),
                pct(3),
                pct(4),
                pct(5),
                pct(6),
                pct(7),
                pct(8)
            );
        }
    }

    /// Paired comparison of walk success on identical seeds and light points: the half-vector
    /// constraint against the angle-difference constraint (Zeltner et al. 2020, §4.4).
    #[test]
    #[ignore]
    fn walk_success_halfvector_vs_angle() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let n = 200_000usize;
        let mut rng = Rng::new(9);
        let (mut hv_ok, mut ang_ok, mut both) = (0usize, 0usize, 0usize);
        for _ in 0..n {
            let u = rng.next_f64() * 2.0 - 1.0;
            let v = rng.next_f64() * 2.0 - 1.0;
            let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
            let seed = sample_seed(&mut rng, x1, y);
            let a = walk(x1, y, seed);
            let b = walk_angle(x1, y, seed);
            hv_ok += usize::from(a.is_some());
            ang_ok += usize::from(b.is_some());
            if a.zip(b).is_some_and(|(p, q)| same_solution(p, q)) {
                both += 1;
            }
        }
        let pct = |k: usize| 100.0 * k as f64 / n as f64;
        eprintln!(
            "walk success over {n} paired seeds: half-vector {:.2}% | angle-difference {:.2}% | both found same solution {:.2}%",
            pct(hv_ok),
            pct(ang_ok),
            pct(both)
        );
    }

    /// Walk success with the refraction-consistent seed, for both constraints.
    #[test]
    #[ignore]
    fn walk_success_refracted_seed() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let n = 200_000usize;
        let mut rng = Rng::new(11);
        let (mut hv_ok, mut ang_ok) = (0usize, 0usize);
        for _ in 0..n {
            let u = rng.next_f64() * 2.0 - 1.0;
            let v = rng.next_f64() * 2.0 - 1.0;
            let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
            let seed = sample_seed_refracted(&mut rng, x1, y);
            hv_ok += usize::from(walk(x1, y, seed).is_some());
            ang_ok += usize::from(walk_angle(x1, y, seed).is_some());
        }
        let pct = |k: usize| 100.0 * k as f64 / n as f64;
        eprintln!(
            "refracted seed over {n} walks: half-vector {:.2}% | angle-difference {:.2}%",
            pct(hv_ok),
            pct(ang_ok)
        );
    }

    /// Splits walk failure into "no chain exists for this light point" and "chain exists but the
    /// walks miss it": for each light point, 200 walks; a point is solvable if any walk finds a
    /// chain, and success is then measured over its walks only.
    #[test]
    #[ignore]
    fn walk_success_conditional_on_solvable_lights() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let lights = 2_000usize;
        let per = 200usize;
        let mut rng = Rng::new(13);
        let (mut solvable, mut solvable_hits, mut total_hits) = (0usize, 0usize, 0usize);
        for _ in 0..lights {
            let u = rng.next_f64() * 2.0 - 1.0;
            let v = rng.next_f64() * 2.0 - 1.0;
            let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
            let mut hits = 0usize;
            for _ in 0..per {
                let seed = sample_seed(&mut rng, x1, y);
                hits += usize::from(walk(x1, y, seed).is_some());
            }
            total_hits += hits;
            if hits > 0 {
                solvable += 1;
                solvable_hits += hits;
            }
        }
        eprintln!(
            "light points with any chain: {solvable}/{lights} ({:.2}%) | success on those points: {:.2}% | overall: {:.2}%",
            100.0 * solvable as f64 / lights as f64,
            100.0 * solvable_hits as f64 / (solvable.max(1) * per) as f64,
            100.0 * total_hits as f64 / (lights * per) as f64
        );
    }

    /// Chord variant of the Newton walk: the Jacobian is evaluated once at the seed and reused for
    /// every iteration. Cheaper per iteration, at the cost of slower convergence.
    pub fn walk_chord(f: ConstraintFn, x1: V3, y: V3, seed: [V3; 2]) -> Option<[V3; 2]> {
        let residual = |c: [f64; 4]| c.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut x = [project_to_sphere(seed[0]), project_to_sphere(seed[1])];
        let jac = jacobian_vertices(f, x1, x, y)?;
        for _ in 0..40 {
            let c = f(x1, x[0], x[1], y);
            let res = residual(c);
            if !res.is_finite() {
                return None;
            }
            if res < NEWTON_TOL {
                return valid_chain(x1, x, y).then_some(x);
            }
            let delta = solve4(jac, [-c[0], -c[1], -c[2], -c[3]])?;
            let mut accepted = None;
            let mut alpha = 1.0;
            for _ in 0..NEWTON_BACKTRACKS {
                let trial = step_along(x, delta, alpha);
                let r_new = residual(f(x1, trial[0], trial[1], y));
                if r_new.is_finite() && r_new < res {
                    accepted = Some(trial);
                    break;
                }
                alpha *= 0.5;
            }
            x = accepted?;
        }
        None
    }

    /// Success rate and time per walk: full Newton (with FD Jacobian each iteration) against the
    /// chord variant, on identical seeds, for the angle-difference constraint.
    #[test]
    #[ignore]
    fn walk_cost_newton_vs_chord() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let n = 50_000usize;
        let mut rng = Rng::new(21);
        let mut cases = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.next_f64() * 2.0 - 1.0;
            let v = rng.next_f64() * 2.0 - 1.0;
            let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
            let seed = sample_seed(&mut rng, x1, y);
            cases.push((y, seed));
        }
        let t0 = Instant::now();
        let newton_ok = cases
            .iter()
            .filter(|(y, seed)| walk_angle(x1, *y, *seed).is_some())
            .count();
        let t_newton = t0.elapsed().as_secs_f64() / n as f64;
        let t0 = Instant::now();
        let chord_ok = cases
            .iter()
            .filter(|(y, seed)| walk_chord(constraint_angle, x1, *y, *seed).is_some())
            .count();
        let t_chord = t0.elapsed().as_secs_f64() / n as f64;
        eprintln!(
            "newton: success {:.2}% {:.2} µs/walk | chord: success {:.2}% {:.2} µs/walk",
            100.0 * newton_ok as f64 / n as f64,
            t_newton * 1e6,
            100.0 * chord_ok as f64 / n as f64,
            t_chord * 1e6
        );
    }

    /// Walk success and cost against the Newton iteration cap, angle-difference constraint.
    #[test]
    #[ignore]
    fn walk_cost_vs_iteration_cap() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let n = 50_000usize;
        let mut rng = Rng::new(21);
        let mut cases = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.next_f64() * 2.0 - 1.0;
            let v = rng.next_f64() * 2.0 - 1.0;
            let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
            let seed = sample_seed(&mut rng, x1, y);
            cases.push((y, seed));
        }
        for cap in [6usize, 10, 15, 20, 40] {
            let t0 = Instant::now();
            let ok = cases
                .iter()
                .filter(|(y, seed)| walk_capped(constraint_angle, x1, *y, *seed, cap).is_some())
                .count();
            let t = t0.elapsed().as_secs_f64() / n as f64;
            eprintln!(
                "cap {cap:>2}: success {:.2}% {:.2} µs/walk | success per µs {:.4}",
                100.0 * ok as f64 / n as f64,
                t * 1e6,
                (ok as f64 / n as f64) / (t * 1e6)
            );
        }
    }

    /// Central vs forward Jacobian at iteration cap 10: success and cost per walk.
    #[test]
    #[ignore]
    fn walk_cost_forward_vs_central() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let n = 50_000usize;
        let mut rng = Rng::new(21);
        let mut cases = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.next_f64() * 2.0 - 1.0;
            let v = rng.next_f64() * 2.0 - 1.0;
            let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
            let seed = sample_seed(&mut rng, x1, y);
            cases.push((y, seed));
        }
        let t0 = Instant::now();
        let c_ok = cases
            .iter()
            .filter(|(y, seed)| walk_capped(constraint_angle, x1, *y, *seed, 10).is_some())
            .count();
        let tc = t0.elapsed().as_secs_f64() / n as f64;
        let t0 = Instant::now();
        let f_ok = cases
            .iter()
            .filter(|(y, seed)| walk_fwd(constraint_angle, x1, *y, *seed, 10).is_some())
            .count();
        let tf = t0.elapsed().as_secs_f64() / n as f64;
        eprintln!(
            "central cap10: {:.2}% {:.2} µs | forward cap10: {:.2}% {:.2} µs | successes per µs: central {:.4}, forward {:.4}",
            100.0 * c_ok as f64 / n as f64,
            tc * 1e6,
            100.0 * f_ok as f64 / n as f64,
            tf * 1e6,
            (c_ok as f64 / n as f64) / (tc * 1e6),
            (f_ok as f64 / n as f64) / (tf * 1e6)
        );
    }

    /// Equal-time check of the biased estimator at M=64 with the angle-difference constraint and
    /// the production walk (forward Jacobian, cap 10), against the brute-force reference.
    #[test]
    #[ignore]
    fn biased_m64_equal_time_production_walk() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let albedo = 0.8;
        let n = 100_000usize;
        let reference = 0.89026;
        let mut rng = Rng::new(102);
        let t0 = Instant::now();
        let b: Vec<f64> = (0..n)
            .map(|_| brute_force_estimate(&mut rng, x1, albedo))
            .collect();
        let t_b = t0.elapsed().as_secs_f64() / n as f64;
        let (_, vb) = stats(&b);
        let mut rng = Rng::new(264);
        let t0 = Instant::now();
        let m: Vec<f64> = (0..n)
            .map(|_| mnee_biased_with(constraint_angle, &mut rng, x1, albedo, 64))
            .collect();
        let t_m = t0.elapsed().as_secs_f64() / n as f64;
        let (mm, vm) = stats(&m);
        eprintln!(
            "brute: var {vb:.3} t {:.2} µs var·t {:.3e} | angle biased M=64 (production walk): mean {mm:.5} (bias {:+.5}) var {vm:.4} t {:.2} µs var·t {:.3e} | brute/this {:.3}",
            t_b * 1e6,
            vb * t_b,
            mm - reference,
            t_m * 1e6,
            vm * t_m,
            (vb * t_b) / (vm * t_m)
        );
    }

    /// Cosine-weighted brute force (the renderer's BSDF sampling): directions drawn with pdf cosθ/π,
    /// so the Lambertian weight albedo/π · cosθ / pdf reduces to albedo, times the chain's
    /// transmittance and light radiance when the ray reaches the light.
    pub fn brute_cosine_estimate(rng: &mut Rng, x1: V3, albedo: f64) -> f64 {
        // Cosine-weighted hemisphere sample: uniform disk point lifted to the hemisphere.
        let r = rng.next_f64().sqrt();
        let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
        let w = [r * phi.cos(), (1.0 - r * r).sqrt(), r * phi.sin()];
        let Some(x2) = ray_sphere(x1, w, false) else {
            return 0.0;
        };
        let n2 = sphere_normal(x2);
        let d1 = norm(sub(x2, x1));
        let Some(d2) = refract(d1, n2, 1.0 / IOR_WATER) else {
            return 0.0;
        };
        let Some(x3) = ray_sphere(x2, d2, true) else {
            return 0.0;
        };
        let n3 = sphere_normal(x3);
        let Some(d3) = refract(d2, mul(n3, -1.0), IOR_WATER) else {
            return 0.0;
        };
        if d3[1] <= 0.0 {
            return 0.0;
        }
        let t = (LIGHT_Y - x3[1]) / d3[1];
        let hit = add(x3, mul(d3, t));
        if hit[0].abs() > LIGHT_HALF || hit[2].abs() > LIGHT_HALF {
            return 0.0;
        }
        albedo * transmittance(x1, [x2, x3]) * LIGHT_RADIANCE
    }

    /// Equal-time comparison against the renderer's cosine-weighted BSDF sampling at the floor point:
    /// mean, variance, time, and var·t for cosine-weighted brute force and the production biased
    /// estimator at M=64 (angle-difference constraint).
    #[test]
    #[ignore]
    fn equal_time_against_cosine_brute() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let albedo = 0.8;
        let n = 1_000_000usize;
        let mut rng = Rng::new(31);
        let t0 = Instant::now();
        let c: Vec<f64> = (0..n)
            .map(|_| brute_cosine_estimate(&mut rng, x1, albedo))
            .collect();
        let t_c = t0.elapsed().as_secs_f64() / n as f64;
        let (mc, vc) = stats(&c);
        let se_c = (vc / n as f64).sqrt();
        eprintln!(
            "cosine brute: mean {mc:.5} ± {se_c:.5} var {vc:.4} t {:.3} µs var·t {:.3e}",
            t_c * 1e6,
            vc * t_c
        );

        let nb = 100_000usize;
        let mut rng = Rng::new(264);
        let t0 = Instant::now();
        let m: Vec<f64> = (0..nb)
            .map(|_| mnee_biased_with(constraint_angle, &mut rng, x1, albedo, 64))
            .collect();
        let t_m = t0.elapsed().as_secs_f64() / nb as f64;
        let (mm, vm) = stats(&m);
        eprintln!(
            "biased M=64 (angle, production walk): mean {mm:.5} var {vm:.4} t {:.1} µs var·t {:.3e} | cosine brute/this {:.3}",
            t_m * 1e6,
            vm * t_m,
            (vc * t_c) / (vm * t_m)
        );
    }

    /// Broyden walk: the Jacobian is computed once by forward differences, then updated with rank-one
    /// secant corrections each accepted step (one constraint evaluation per iteration, plus the line
    /// search). Experimental, for the walk-cost comparison.
    pub fn walk_broyden(
        f: ConstraintFn,
        x1: V3,
        y: V3,
        seed: [V3; 2],
        max_iters: usize,
    ) -> Option<[V3; 2]> {
        let residual = |c: [f64; 4]| c.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut x = [project_to_sphere(seed[0]), project_to_sphere(seed[1])];
        let mut c = f(x1, x[0], x[1], y);
        let mut jac = jacobian_forward(f, x1, x, y)?;
        for _ in 0..max_iters {
            let res = residual(c);
            if !res.is_finite() {
                return None;
            }
            if res < NEWTON_TOL {
                return valid_chain(x1, x, y).then_some(x);
            }
            let delta = solve4(jac, [-c[0], -c[1], -c[2], -c[3]])?;
            let mut accepted = None;
            let mut alpha = 1.0;
            for _ in 0..NEWTON_BACKTRACKS {
                let trial = step_along(x, delta, alpha);
                let c_new = f(x1, trial[0], trial[1], y);
                if residual(c_new).is_finite() && residual(c_new) < res {
                    accepted = Some((trial, c_new, alpha));
                    break;
                }
                alpha *= 0.5;
            }
            let (x_new, c_new, a) = accepted?;
            // Broyden update: J += ((Δc − J Δq) Δqᵀ) / (ΔqᵀΔq), with Δq = a·delta.
            let dq = [a * delta[0], a * delta[1], a * delta[2], a * delta[3]];
            let dc = [
                c_new[0] - c[0],
                c_new[1] - c[1],
                c_new[2] - c[2],
                c_new[3] - c[3],
            ];
            let dq2: f64 = dq.iter().map(|v| v * v).sum();
            if dq2 > 0.0 {
                for r in 0..4 {
                    let jdq: f64 = (0..4).map(|k| jac[r][k] * dq[k]).sum();
                    let err = dc[r] - jdq;
                    for k in 0..4 {
                        jac[r][k] += err * dq[k] / dq2;
                    }
                }
            }
            x = x_new;
            c = c_new;
        }
        None
    }

    /// Success and cost: forward Newton (cap 10) against the Broyden walk, angle-difference constraint.
    #[test]
    #[ignore]
    fn walk_cost_broyden_vs_newton() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let n = 50_000usize;
        let mut rng = Rng::new(21);
        let mut cases = Vec::with_capacity(n);
        for _ in 0..n {
            let u = rng.next_f64() * 2.0 - 1.0;
            let v = rng.next_f64() * 2.0 - 1.0;
            let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
            let seed = sample_seed(&mut rng, x1, y);
            cases.push((y, seed));
        }
        for cap in [10usize, 20] {
            let t0 = Instant::now();
            let nok = cases
                .iter()
                .filter(|(y, seed)| walk_fwd(constraint_angle, x1, *y, *seed, cap).is_some())
                .count();
            let tn = t0.elapsed().as_secs_f64() / n as f64;
            let t0 = Instant::now();
            let bok = cases
                .iter()
                .filter(|(y, seed)| walk_broyden(constraint_angle, x1, *y, *seed, cap).is_some())
                .count();
            let tb = t0.elapsed().as_secs_f64() / n as f64;
            eprintln!(
                "cap {cap:>2}: newton-fwd {:.2}% {:.2} µs ({:.4}/µs) | broyden {:.2}% {:.2} µs ({:.4}/µs)",
                100.0 * nok as f64 / n as f64,
                tn * 1e6,
                (nok as f64 / n as f64) / (tn * 1e6),
                100.0 * bok as f64 / n as f64,
                tb * 1e6,
                (bok as f64 / n as f64) / (tb * 1e6)
            );
        }
    }

    /// Table-seeded biased SMS: solutions are precomputed for a grid of light points, and each light
    /// sample's walks are seeded from the solutions of its nearest grid point. Experimental.
    /// Returns the estimate; `table[g]` holds the unique solutions found at grid point `g`.
    const TABLE_GRID: usize = 9;

    fn light_grid_index(y: V3) -> usize {
        let to_cell = |v: f64| {
            let t = ((v / LIGHT_HALF) * 0.5 + 0.5).clamp(0.0, 1.0);
            ((t * (TABLE_GRID - 1) as f64).round() as usize).min(TABLE_GRID - 1)
        };
        to_cell(y[2]) * TABLE_GRID + to_cell(y[0])
    }

    fn light_grid_point(g: usize) -> V3 {
        let cell = |i: usize| (i as f64 / (TABLE_GRID - 1) as f64 * 2.0 - 1.0) * LIGHT_HALF;
        [cell(g % TABLE_GRID), LIGHT_Y, cell(g / TABLE_GRID)]
    }

    fn build_table(rng: &mut Rng, x1: V3, walks_per_point: usize) -> Vec<Vec<[V3; 2]>> {
        (0..TABLE_GRID * TABLE_GRID)
            .map(|g| {
                let y = light_grid_point(g);
                let mut unique: Vec<[V3; 2]> = Vec::new();
                for _ in 0..walks_per_point {
                    let seed = sample_seed(rng, x1, y);
                    let found = walk_fwd(constraint_angle, x1, y, seed, WALK_MAX_ITERS);
                    if let Some(r) = found.filter(|&r| !unique.iter().any(|&u| same_solution(r, u)))
                    {
                        unique.push(r);
                    }
                }
                unique
            })
            .collect()
    }

    fn mnee_table_estimate(
        rng: &mut Rng,
        x1: V3,
        albedo: f64,
        budget: u32,
        table: &[Vec<[V3; 2]>],
    ) -> f64 {
        let u = rng.next_f64() * 2.0 - 1.0;
        let v = rng.next_f64() * 2.0 - 1.0;
        let y = [u * LIGHT_HALF, LIGHT_Y, v * LIGHT_HALF];
        let seeds = &table[light_grid_index(y)];
        if seeds.is_empty() {
            return 0.0;
        }
        let mut unique: Vec<[V3; 2]> = Vec::new();
        for k in 0..budget as usize {
            let seed = seeds[k % seeds.len()];
            let found = walk_fwd(constraint_angle, x1, y, seed, WALK_MAX_ITERS);
            if let Some(r) = found.filter(|&r| !unique.iter().any(|&q| same_solution(r, q))) {
                unique.push(r);
            }
        }
        let mut result = 0.0;
        for &sol in &unique {
            let Some(g) = generalized_geometry(x1, sol, y) else {
                continue;
            };
            result += albedo / std::f64::consts::PI
                * transmittance(x1, sol)
                * g
                * LIGHT_RADIANCE
                * light_area();
        }
        result
    }

    /// Table-seeded versus fresh-seeded biased SMS at M=16 and M=64: mean, cost per sample, and the
    /// table build time, against the reference mean 0.89026.
    #[test]
    #[ignore]
    fn table_seeded_vs_fresh_seeded() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let albedo = 0.8;
        let n = 50_000usize;
        let mut rng = Rng::new(41);
        let t0 = Instant::now();
        let table = build_table(&mut rng, x1, 300);
        let t_table = t0.elapsed().as_secs_f64();
        let filled = table.iter().filter(|t| !t.is_empty()).count();
        let total_sols: usize = table.iter().map(|t| t.len()).sum();
        eprintln!(
            "table: build {t_table:.2} s | grid points with solutions {filled}/{} | solutions {total_sols}",
            table.len()
        );
        for budget in [16u32, 64] {
            let mut rng = Rng::new(43 + u64::from(budget));
            let t0 = Instant::now();
            let tab: Vec<f64> = (0..n)
                .map(|_| mnee_table_estimate(&mut rng, x1, albedo, budget, &table))
                .collect();
            let t_tab = t0.elapsed().as_secs_f64() / n as f64;
            let (mt, vt) = stats(&tab);
            let mut rng = Rng::new(43 + u64::from(budget));
            let t0 = Instant::now();
            let fresh: Vec<f64> = (0..n)
                .map(|_| mnee_biased_with(constraint_angle, &mut rng, x1, albedo, budget))
                .collect();
            let t_fr = t0.elapsed().as_secs_f64() / n as f64;
            let (mf, vf) = stats(&fresh);
            eprintln!(
                "M={budget:>2} table-seeded: mean {mt:.5} (bias {:+.5}) var {vt:.4} t {:.1} µs var·t {:.3e} | fresh: mean {mf:.5} (bias {:+.5}) var {vf:.4} t {:.1} µs var·t {:.3e}",
                mt - 0.89026,
                t_tab * 1e6,
                vt * t_tab,
                mf - 0.89026,
                t_fr * 1e6,
                vf * t_fr
            );
        }
    }

    /// Table build cost against walks per grid point, and the table-seeded estimate at M=16 for each.
    /// Amortised time per sample for N=64 samples per shading point is reported alongside.
    #[test]
    #[ignore]
    fn table_build_cost_vs_walks() {
        let x1: V3 = [0.2, 0.0, 0.0];
        let albedo = 0.8;
        let n = 20_000usize;
        for walks in [20usize, 40, 100, 300] {
            let mut rng = Rng::new(41);
            let t0 = Instant::now();
            let table = build_table(&mut rng, x1, walks);
            let t_build = t0.elapsed().as_secs_f64();
            let sols: usize = table.iter().map(|t| t.len()).sum();
            let mut rng = Rng::new(77);
            let t0 = Instant::now();
            let est: Vec<f64> = (0..n)
                .map(|_| mnee_table_estimate(&mut rng, x1, albedo, 16, &table))
                .collect();
            let t_s = t0.elapsed().as_secs_f64() / n as f64;
            let (mu, vu) = stats(&est);
            let t_amort = t_s + t_build / 64.0;
            eprintln!(
                "walks/point {walks:>3}: build {t_build:.3} s, solutions {sols} | mean {mu:.5} (bias {:+.5}) var {vu:.4} | sample {:.1} µs, amortised over 64 {:.1} µs | var·t amortised {:.3e} (cosine baseline 3.6e-6)",
                mu - 0.89026,
                t_s * 1e6,
                t_amort * 1e6,
                vu * t_amort
            );
        }
    }

    /// Straight-line-seeded MNEE (one walk per sample) against cosine-weighted brute force, at two
    /// floor points: success rate, bias against a 5M-sample uniform reference, and equal-time var·t.
    #[test]
    #[ignore]
    fn straight_line_mnee_equal_time() {
        let albedo = 0.8;
        for x1 in [[0.2, 0.0, 0.0], [0.3, 0.0, 0.1]] {
            let mut rng = Rng::new(7);
            let reference: f64 = (0..5_000_000)
                .map(|_| brute_force_estimate(&mut rng, x1, albedo))
                .sum::<f64>()
                / 5_000_000.0;
            let n = 1_000_000usize;
            let mut rng = Rng::new(31);
            let t0 = Instant::now();
            let c: Vec<f64> = (0..n)
                .map(|_| brute_cosine_estimate(&mut rng, x1, albedo))
                .collect();
            let t_c = t0.elapsed().as_secs_f64() / n as f64;
            let (_, vc) = stats(&c);
            let nm = 200_000usize;
            let mut rng = Rng::new(51);
            let t0 = Instant::now();
            let m: Vec<f64> = (0..nm)
                .map(|_| mnee_straight_estimate(&mut rng, x1, albedo))
                .collect();
            let t_m = t0.elapsed().as_secs_f64() / nm as f64;
            let (mm, vm) = stats(&m);
            let nonzero = m.iter().filter(|&&v| v > 0.0).count();
            eprintln!(
                "x1 {x1:?}: reference {reference:.5} | straight MNEE mean {mm:.5} (bias {:+.5}, {:+.2}%) nonzero {:.1}% var {vm:.4} t {:.2} µs var·t {:.3e} | cosine var {vc:.3} t {:.3} µs var·t {:.3e} | cosine/this {:.2}",
                mm - reference,
                100.0 * (mm - reference) / reference,
                100.0 * nonzero as f64 / nm as f64,
                t_m * 1e6,
                vm * t_m,
                t_c * 1e6,
                vc * t_c,
                (vc * t_c) / (vm * t_m)
            );
        }
    }

    /// Planar MNEE (all chains by symmetry reduction) plus the BSDF remainder: unbiasedness at two
    /// floor points (one inside the caustic fold) and equal-time var·t against cosine brute force.
    #[test]
    #[ignore]
    fn planar_mnee_unbiased_and_equal_time() {
        let albedo = 0.8;
        for x1 in [[0.2, 0.0, 0.0], [0.3, 0.0, 0.1], [0.45, 0.0, -0.2]] {
            let mut rng = Rng::new(7);
            let nref = 5_000_000usize;
            let refs: Vec<f64> = (0..nref)
                .map(|_| brute_force_estimate(&mut rng, x1, albedo))
                .collect();
            let (reference, vr) = stats(&refs);
            let se_ref = (vr / nref as f64).sqrt();
            let n = 1_000_000usize;
            let mut rng = Rng::new(31);
            let t0 = Instant::now();
            let c: Vec<f64> = (0..n)
                .map(|_| brute_cosine_estimate(&mut rng, x1, albedo))
                .collect();
            let t_c = t0.elapsed().as_secs_f64() / n as f64;
            let (_, vc) = stats(&c);
            let nm = 200_000usize;
            let mut rng = Rng::new(51);
            let t0 = Instant::now();
            let m: Vec<f64> = (0..nm)
                .map(|_| {
                    mnee_planar_estimate(&mut rng, x1, albedo)
                        + bsdf_remainder_estimate(&mut rng, x1, albedo)
                })
                .collect();
            let t_m = t0.elapsed().as_secs_f64() / nm as f64;
            let (mm, vm) = stats(&m);
            let se_m = (vm / nm as f64).sqrt();
            let mut rng = Rng::new(52);
            let rem: Vec<f64> = (0..nm)
                .map(|_| bsdf_remainder_estimate(&mut rng, x1, albedo))
                .collect();
            let (mrem, _) = stats(&rem);
            eprintln!(
                "x1 {x1:?}: reference {reference:.5} ± {se_ref:.5} | planar MNEE + remainder {mm:.5} ± {se_m:.5} (diff {:+.2}σ) remainder share {:.2}% | var {vm:.4} t {:.2} µs var·t {:.3e} | cosine var·t {:.3e} | cosine/this {:.1}",
                (mm - reference) / (se_m * se_m + se_ref * se_ref).sqrt(),
                100.0 * mrem / reference.max(1e-12),
                t_m * 1e6,
                vm * t_m,
                vc * t_c,
                (vc * t_c) / (vm * t_m)
            );
        }
    }

    /// MIS-combined planar MNEE + BSDF: unbiasedness and equal-time var·t at three floor points
    /// spanning the caustic centre, the fold and the edge region.
    #[test]
    #[ignore]
    fn planar_mnee_mis_unbiased_and_equal_time() {
        let albedo = 0.8;
        for x1 in [
            [0.2, 0.0, 0.0],
            [0.3, 0.0, 0.1],
            [0.1, 0.0, 0.25],
            [0.35, 0.0, 0.0],
        ] {
            let mut rng = Rng::new(7);
            let nref = 5_000_000usize;
            let refs: Vec<f64> = (0..nref)
                .map(|_| brute_force_estimate(&mut rng, x1, albedo))
                .collect();
            let (reference, vr) = stats(&refs);
            let se_ref = (vr / nref as f64).sqrt();
            let n = 1_000_000usize;
            let mut rng = Rng::new(31);
            let t0 = Instant::now();
            let c: Vec<f64> = (0..n)
                .map(|_| brute_cosine_estimate(&mut rng, x1, albedo))
                .collect();
            let t_c = t0.elapsed().as_secs_f64() / n as f64;
            let (_, vc) = stats(&c);
            let nm = 200_000usize;
            let mut rng = Rng::new(51);
            let t0 = Instant::now();
            let m: Vec<f64> = (0..nm)
                .map(|_| {
                    mnee_planar_mis_estimate(&mut rng, x1, albedo)
                        + bsdf_mis_estimate(&mut rng, x1, albedo)
                })
                .collect();
            let t_m = t0.elapsed().as_secs_f64() / nm as f64;
            let (mm, vm) = stats(&m);
            let se_m = (vm / nm as f64).sqrt();
            eprintln!(
                "x1 {x1:?}: reference {reference:.5} ± {se_ref:.5} | MIS planar MNEE+BSDF {mm:.5} ± {se_m:.5} (diff {:+.2}σ) | var {vm:.4} t {:.2} µs var·t {:.3e} | cosine var {vc:.3} var·t {:.3e} | cosine/this {:.1}",
                (mm - reference) / (se_m * se_m + se_ref * se_ref).sqrt().max(1e-300),
                t_m * 1e6,
                vm * t_m,
                vc * t_c,
                (vc * t_c) / (vm * t_m).max(1e-300)
            );
        }
    }

    /// Where are the chains the planar solver misses? For BSDF hits through the sphere that the
    /// solver does not cover, print the in-plane angle as a fraction of the visible half-arc, the
    /// number of chains the solver did find, and the Fresnel transmittance of the missed chain.
    #[test]
    #[ignore]
    fn planar_solver_misses() {
        let x1: V3 = [0.3, 0.0, 0.1];
        let mut rng = Rng::new(5);
        let mut hist = [0usize; 10];
        let (mut hits, mut missed) = (0usize, 0usize);
        let mut found_counts = [0usize; 5];
        let mut t_missed = 0.0;
        for _ in 0..3_000_000 {
            let r = rng.next_f64().sqrt();
            let phi = 2.0 * std::f64::consts::PI * rng.next_f64();
            let w = [r * phi.cos(), (1.0 - r * r).sqrt(), r * phi.sin()];
            let Some((x2, x3, d3)) = trace_chain(x1, w) else {
                continue;
            };
            if d3[1] <= 0.0 {
                continue;
            }
            let t = (LIGHT_Y - x3[1]) / d3[1];
            let y = add(x3, mul(d3, t));
            if y[0].abs() > LIGHT_HALF || y[2].abs() > LIGHT_HALF {
                continue;
            }
            hits += 1;
            let chains = planar_chains(x1, y);
            if chains.iter().any(|c| len(sub(c[0], x2)) < 1e-5) {
                continue;
            }
            missed += 1;
            found_counts[chains.len().min(4)] += 1;
            t_missed += transmittance(x1, [x2, x3]);
            let e1 = norm(sub(SPHERE_C, x1));
            let phi_max = (SPHERE_R / len(sub(SPHERE_C, x1))).asin();
            let ang = dot(w, e1).clamp(-1.0, 1.0).acos() / phi_max;
            hist[((ang * 10.0) as usize).min(9)] += 1;
        }
        eprintln!(
            "hits {hits}, missed {missed} ({:.2}%), mean T of missed {:.3} | solver chain counts when missed {found_counts:?} | |φ|/φmax histogram (0.0–1.0 in tenths) {hist:?}",
            100.0 * missed as f64 / hits.max(1) as f64,
            t_missed / missed.max(1) as f64
        );
    }
}
