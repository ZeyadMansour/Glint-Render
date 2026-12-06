//! Principled BSDF reference (M2): a Lambertian lobe plus a GGX microfacet
//! specular lobe with visible-normal sampling, mixed by a lobe-selection
//! probability. The WGSL twin lives in `wgsl/common/bsdf.wgsl`.
//!
//! Model (directions in the local shading frame, `z` = shading normal, `wo.z > 0`):
//!
//! * diffuse: `f_d = (1 - metallic) · albedo / π · (1 - F_d(wo)) · (1 - F_d(wi))`,
//!   where `F_d = specular · Schlick(F0 = 0.08)`; specular = 0 gives exact Lambert.
//!   The product form is symmetric, so `f` stays exactly reciprocal while the
//!   diffuse lobe no longer over-counts energy at grazing angles.
//! * specular: `f_s = D · G2 · F / (4 · wo.z · wi.z)` with GGX `D`, height-correlated
//!   Smith `G2`, Schlick `F` on `F0 = mix(0.08 · specular, albedo, metallic)`,
//!   sampled from the visible normal distribution (VNDF).
//! * the lobe is chosen with `p_spec = clamp(metallic + (1-metallic)·0.5·specular, 0, 0.99)`.
//!   `pdf = p_spec·pdf_s + (1-p_spec)·pdf_d` is the exact density of that strategy,
//!   so the estimator `f·cos/pdf` stays unbiased and MIS weights are consistent.
//!
//! Multiple-scattering energy compensation (Kulla & Conty 2017) is included in
//! [`Bsdf::eval`]; [`Bsdf::eval_base`] is the single-scattering model that Mitsuba's
//! `roughconductor` implements, kept for the cross-check tests.
//!
//! References: B. Walter et al., "Microfacet Models for Refraction through Rough
//! Surfaces", EGSR 2007 (GGX, Smith Λ); E. Heitz, "Sampling the GGX Distribution
//! of Visible Normals", JCGT 7(4), 2018 (VNDF); C. Schlick, 1994 (Fresnel
//! approximation); B. Burley, "Physically-Based Shading at Disney", SIGGRAPH 2012.

use crate::math::*;
use std::f32::consts::PI;

/// Smallest alpha used, avoiding a singular distribution at zero roughness.
pub const MIN_ALPHA: f32 = 1e-3;
/// Upper clamp on lobe-selection probability (both lobes stay reachable).
pub const MAX_SPEC_PROBABILITY: f32 = 0.99;

/// Material parameters the BSDF depends on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bsdf {
    /// Base colour.
    pub albedo: Vec3,
    /// 0 = dielectric, 1 = conductor.
    pub metallic: f32,
    /// Roughness in `[0, 1]`; alpha = roughness².
    pub roughness: f32,
    /// Dielectric specular strength.
    pub specular: f32,
}

/// Result of [`Bsdf::sample`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BsdfSample {
    /// Sampled incident direction (local frame).
    pub wi: Vec3,
    /// BSDF value `f(wo, wi)`.
    pub f: Vec3,
    /// Solid-angle density of the sample.
    pub pdf: f32,
}

/// GGX normal distribution `D(h_z)`.
pub fn ggx_d(h_z: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = h_z * h_z * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

/// Smith Λ for GGX (Walter et al. 2007, eq. 34).
pub fn ggx_lambda(c: f32, alpha: f32) -> f32 {
    let c2 = c.max(1e-8).powi(2);
    let tan2 = (1.0 - c2) / c2;
    (-1.0 + (1.0 + alpha * alpha * tan2).sqrt()) * 0.5
}

/// Smith G1 for GGX.
pub fn ggx_g1(c: f32, alpha: f32) -> f32 {
    1.0 / (1.0 + ggx_lambda(c, alpha))
}

/// Schlick Fresnel `F0 + (F90 - F0)·(1 - cosθ)⁵`. With `F0 = F90 = 0` the
/// reflectance is exactly zero, which is what a Lambertian surface needs.
pub fn fresnel(f0: Vec3, f90: f32, cos_theta: f32) -> Vec3 {
    let m = (1.0 - cos_theta).clamp(0.0, 1.0);
    let m5 = m * m * m * m * m;
    [0, 1, 2].map(|i| f0[i] + (f90 - f0[i]) * m5)
}

/// Grazing reflectance: `specular` for dielectrics, 1 for conductors.
pub fn f90(metallic: f32, specular: f32) -> f32 {
    metallic + (1.0 - metallic) * specular
}

/// Cosine-weighted hemisphere direction around +z.
pub fn cosine_hemisphere(u1: f32, u2: f32) -> Vec3 {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    [r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt()]
}

/// Visible-normal sampling of a GGX microfacet normal (Heitz 2018, Algorithm 2).
pub fn sample_vndf(wo: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    // Stretch the view direction to the hemisphere configuration.
    let vh = normalize([alpha * wo[0], alpha * wo[1], wo[2]]);
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 0.0 {
        scale([-vh[1], vh[0], 0.0], 1.0 / lensq.sqrt())
    } else {
        [1.0, 0.0, 0.0]
    };
    let t2 = cross(vh, t1);
    // Sample the projected disk, warped towards the visible hemisphere.
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let p1 = r * phi.cos();
    let mut p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh[2]);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;
    let p3 = (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let nh = add(add(scale(t1, p1), scale(t2, p2)), scale(vh, p3));
    // Unstretch back to the ellipsoid.
    normalize([alpha * nh[0], alpha * nh[1], nh[2].max(0.0)])
}

impl Bsdf {
    /// Alpha = roughness², with a floor.
    pub fn alpha(&self) -> f32 {
        (self.roughness * self.roughness).max(MIN_ALPHA)
    }

    /// Normal-incidence specular reflectance.
    pub fn f0(&self) -> Vec3 {
        let d = 0.08 * self.specular;
        [0, 1, 2].map(|i| d + (self.albedo[i] - d) * self.metallic)
    }

    /// Probability of choosing the specular lobe.
    pub fn p_spec(&self) -> f32 {
        // Conductors sample both lobes equally, so the cosine lobe (which carries the
        // multiple-scattering term) is always reachable.
        (0.5 * (self.metallic + (1.0 - self.metallic) * self.specular))
            .clamp(0.0, MAX_SPEC_PROBABILITY)
    }

    /// `f(wo, wi)` in the local frame.
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        let base = self.eval_base(wo, wi);
        if wo[2] <= 0.0 || wi[2] <= 0.0 {
            return base;
        }
        // Kulla & Conty (2017): the single-scattering lobe loses (1 - E) of its energy;
        // the multiple-scattering term returns it with the cosine-weighted mean
        // Fresnel F̄ = F0 + (1 - F0)/21, scaled by (1 - E(μo))(1 - E(μi)) / (π(1 - Ē)).
        // Zero for dielectrics without specular (F0 = 0).
        let t = crate::ms::table();
        let (r, eo, ei) = (
            self.roughness,
            t.lookup_e(wo[2], self.roughness),
            t.lookup_e(wi[2], self.roughness),
        );
        let eavg = t.lookup_eavg(r);
        let f0 = self.f0();
        let mut out = base;
        let denom = PI * (1.0 - eavg).max(1e-4);
        for c in 0..3 {
            let fbar = if f0[c] > 0.0 {
                f0[c] + (1.0 - f0[c]) / 21.0
            } else {
                0.0
            };
            out[c] += fbar * (1.0 - eo) * (1.0 - ei) / denom;
        }
        out
    }

    /// Single-scattering GGX + Lambert, without energy compensation (the model
    /// Mitsuba 3's `roughconductor` implements; used for cross-checks).
    pub fn eval_base(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        if wo[2] <= 0.0 || wi[2] <= 0.0 {
            return [0.0; 3];
        }
        let f0d = [0.08 * self.specular; 3];
        let fd = |c: f32| 1.0 - self.specular * fresnel([0.08; 3], 1.0, c)[0];
        let couple = fd(wo[2]) * fd(wi[2]);
        let diffuse = (1.0 - self.metallic) / PI * couple;
        let _ = f0d;
        let h = normalize(add(wo, wi));
        let a = self.alpha();
        let d = ggx_d(h[2], a);
        let g2 = 1.0 / (1.0 + ggx_lambda(wo[2], a) + ggx_lambda(wi[2], a));
        let fr = fresnel(self.f0(), f90(self.metallic, self.specular), dot(wo, h));
        let spec = d * g2 / (4.0 * wo[2] * wi[2]);
        [0, 1, 2].map(|c| diffuse * self.albedo[c] + spec * fr[c])
    }

    /// Solid-angle density of [`Bsdf::sample`] producing `wi`.
    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        if wo[2] <= 0.0 || wi[2] <= 0.0 {
            return 0.0;
        }
        let p = self.p_spec();
        let pd = wi[2] / PI;
        let h = normalize(add(wo, wi));
        let a = self.alpha();
        let wo_dot_h = dot(wo, h);
        // VNDF density of the half vector, then the change of variables to wi.
        let d_vndf = ggx_g1(wo[2], a) * wo_dot_h.max(0.0) * ggx_d(h[2], a) / wo[2];
        let ps = d_vndf / (4.0 * wo_dot_h.abs().max(1e-8));
        p * ps + (1.0 - p) * pd
    }

    /// Sample an incident direction. `None` when the sample is reflected below
    /// the horizon; the caller then terminates the path.
    pub fn sample(&self, wo: Vec3, u1: f32, u2: f32, uc: f32) -> Option<BsdfSample> {
        self.sample_with(wo, u1, u2, uc, true)
    }

    /// As [`Bsdf::sample`]; `compensated = false` evaluates the base model (used
    /// to build the compensation tables themselves).
    pub fn sample_with(
        &self,
        wo: Vec3,
        u1: f32,
        u2: f32,
        uc: f32,
        compensated: bool,
    ) -> Option<BsdfSample> {
        if wo[2] <= 0.0 {
            return None;
        }
        let wi = if uc < self.p_spec() {
            let hm = sample_vndf(wo, self.alpha(), u1, u2);
            sub(scale(hm, 2.0 * dot(wo, hm)), wo)
        } else {
            cosine_hemisphere(u1, u2)
        };
        if wi[2] <= 0.0 {
            return None;
        }
        let pdf = self.pdf(wo, wi);
        (pdf > 0.0).then(|| BsdfSample {
            wi,
            f: if compensated {
                self.eval(wo, wi)
            } else {
                self.eval_base(wo, wi)
            },
            pdf,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stratified 2-D grid of samples in `(0,1)²`.
    fn grid(n: usize) -> impl Iterator<Item = (f32, f32)> {
        (0..n * n).map(move |i| {
            let (x, y) = (i % n, i / n);
            ((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32)
        })
    }

    /// Uniform directions over the whole sphere.
    fn sphere_dirs(n: usize) -> impl Iterator<Item = Vec3> {
        grid(n).map(|(u, v)| {
            let z = 1.0 - 2.0 * u;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * PI * v;
            [r * phi.cos(), r * phi.sin(), z]
        })
    }

    fn mat(albedo: f32, metallic: f32, roughness: f32, specular: f32) -> Bsdf {
        Bsdf {
            albedo: [albedo; 3],
            metallic,
            roughness,
            specular,
        }
    }

    #[test]
    fn lambert_is_exact_cosine_model() {
        let m = mat(0.5, 0.0, 1.0, 0.0);
        let wo = normalize([0.3, 0.1, 0.9]);
        let wi = normalize([-0.2, 0.4, 0.7]);
        assert!((m.eval(wo, wi)[0] - 0.5 / PI).abs() < 1e-6);
        assert!((m.pdf(wo, wi) - wi[2] / PI).abs() < 1e-6);
    }

    /// Regression: a Lambertian surface must be exactly Lambert at all angles,
    /// including grazing (an earlier Schlick with F0 = 0 leaked energy there).
    #[test]
    fn lambert_is_exact_at_grazing_angles() {
        let m = mat(0.5, 0.0, 0.3, 0.0);
        for &z in &[0.02f32, 0.2, 0.5] {
            let wo = normalize([(1.0 - z * z).sqrt(), 0.0, z]);
            let wi = normalize([-(1.0 - 0.7f32 * 0.7).sqrt(), 0.0, 0.7]);
            let f = m.eval(wo, wi)[0];
            assert!((f - 0.5 / PI).abs() < 1e-6, "z {z}: f = {f}");
        }
    }

    #[test]
    fn ggx_distribution_integrates_to_one() {
        // ∫ D(h_z) h_z dω = 2π ∫₀¹ D(z) z dz = 1.
        for alpha in [0.05f32, 0.3, 0.8, 1.0] {
            let n = 2_000_000usize;
            let mut sum = 0.0f64;
            for i in 0..n {
                let z = (i as f32 + 0.5) / n as f32;
                sum += ggx_d(z, alpha) as f64 * z as f64;
            }
            let integral = sum / n as f64 * 2.0 * std::f64::consts::PI;
            assert!((integral - 1.0).abs() < 0.01, "alpha {alpha}: {integral}");
        }
    }

    /// The sampling density integrates over the upper hemisphere to the
    /// probability that a sample is valid (the rest is reflected below the
    /// horizon and discarded). Checked against the empirical valid fraction.
    #[test]
    fn pdf_integral_equals_valid_sample_fraction() {
        for m in [
            mat(1.0, 0.0, 0.3, 1.0),
            mat(1.0, 1.0, 0.1, 0.0),
            mat(1.0, 0.0, 0.9, 0.5),
        ] {
            let wo = normalize([0.4, -0.2, 0.7]);
            let n = 300;
            let mut sum = 0.0f64;
            for w in sphere_dirs(n) {
                if w[2] > 0.0 {
                    sum += m.pdf(wo, w) as f64;
                }
            }
            let integral = sum * 4.0 * PI as f64 / (n * n) as f64;
            let (mut valid, k) = (0usize, 300);
            for (u1, u2) in grid(k) {
                for j in 0..4 {
                    let uc = (j as f32 + 0.5) / 4.0;
                    if m.sample(wo, u1, u2, uc).is_some() {
                        valid += 1;
                    }
                }
            }
            let fraction = valid as f64 / (4 * k * k) as f64;
            assert!(integral <= 1.0 + 1e-3, "{m:?}: ∫pdf = {integral}");
            assert!(
                (integral - fraction).abs() < 0.02,
                "{m:?}: ∫pdf {integral} vs valid fraction {fraction}"
            );
        }
    }

    #[test]
    fn sampled_pdf_matches_pdf_function() {
        let m = mat(0.8, 0.6, 0.4, 0.7);
        let wo = normalize([0.1, 0.5, 0.8]);
        for (u1, u2) in grid(20) {
            for uc in [0.1f32, 0.9] {
                if let Some(s) = m.sample(wo, u1, u2, uc) {
                    let p = m.pdf(wo, s.wi);
                    assert!((s.pdf - p).abs() <= 1e-4 * p.max(1.0), "{} vs {p}", s.pdf);
                    assert!(s.wi[2] > 0.0);
                }
            }
        }
    }

    #[test]
    fn reciprocity() {
        let m = mat(0.7, 0.4, 0.35, 0.8);
        let a = normalize([0.3, 0.2, 0.9]);
        let b = normalize([-0.5, 0.1, 0.6]);
        let (fab, fba) = (m.eval(a, b)[0], m.eval(b, a)[0]);
        assert!((fab - fba).abs() <= 1e-5 * fab.max(1.0), "{fab} vs {fba}");
    }

    #[test]
    fn white_diffuse_conserves_energy() {
        // Dielectric off (specular 0): f·cos/pdf = albedo exactly.
        let m = mat(1.0, 0.0, 1.0, 0.0);
        let wo = normalize([0.2, 0.0, 1.0]);
        let (mut e, n) = (0.0f64, 256);
        for (u1, u2) in grid(n) {
            if let Some(s) = m.sample(wo, u1, u2, 0.5) {
                e += (s.f[0] * s.wi[2] / s.pdf) as f64;
            }
        }
        let albedo = e / (n * n) as f64;
        assert!((albedo - 1.0).abs() < 1e-3, "{albedo}");
    }

    /// Directional albedo E(μ) = ∫ f cos dω, estimated with the sampling
    /// strategy. Lobe selection is stratified uniformly over `uc`, as the
    /// estimator requires.
    fn albedo(m: &Bsdf, mu: f32) -> f64 {
        let wo = [(1.0 - mu * mu).sqrt(), 0.0, mu];
        let (mut e, n, k) = (0.0f64, 200, 16);
        for (u1, u2) in grid(n) {
            for j in 0..k {
                let uc = (j as f32 + 0.5) / k as f32;
                if let Some(s) = m.sample(wo, u1, u2, uc) {
                    e += (s.f[0] * s.wi[2] / s.pdf) as f64;
                }
            }
        }
        e / (k * n * n) as f64
    }

    #[test]
    fn energy_never_exceeds_one() {
        let cases = [
            (0.0, 0.2, 1.0),
            (1.0, 0.2, 0.0),
            (1.0, 0.8, 0.0),
            (0.0, 0.9, 1.0),
        ];
        for &(metal, rough, spec) in &cases {
            let m = mat(1.0, metal, rough, spec);
            for &mu in &[0.1f32, 0.5, 0.95] {
                let e = albedo(&m, mu);
                assert!(
                    e <= 1.01,
                    "metal {metal} rough {rough} spec {spec} mu {mu}: E = {e}"
                );
            }
        }
    }

    /// Directional albedo of a unit-Fresnel GGX conductor, cross-checked against
    /// Mitsuba 3 `roughconductor` (`tests/scripts/ggx_albedo_mitsuba.py`):
    /// roughness 1.0 (alpha 1.0) → 0.3115, roughness √0.5 (alpha 0.5) → 0.6960.
    #[test]
    fn ggx_albedo_matches_mitsuba() {
        // Quadrature of the base (single-scattering) model over the upper hemisphere.
        fn e_base(m: &Bsdf, mu: f32) -> f64 {
            let wo = [(1.0 - mu * mu).sqrt(), 0.0, mu];
            let n = 400;
            let mut q = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let z = (i as f32 + 0.5) / n as f32;
                    let phi = 2.0 * PI * (j as f32 + 0.5) / n as f32;
                    let r = (1.0 - z * z).sqrt();
                    q += (m.eval_base(wo, [r * phi.cos(), r * phi.sin(), z])[0] * z) as f64;
                }
            }
            q / (n * n) as f64 * 2.0 * PI as f64
        }
        let cases = [
            (1.0f32, 0.3115f64),
            (std::f32::consts::FRAC_1_SQRT_2, 0.6960),
        ];
        for (roughness, reference) in cases {
            let e = e_base(&mat(1.0, 1.0, roughness, 0.0), 1.0);
            assert!(
                (e - reference).abs() < 0.02,
                "roughness {roughness}: E = {e}, Mitsuba {reference}"
            );
        }
        // A near-smooth lobe is a spike a uniform grid cannot integrate: sample it instead.
        let smooth = {
            let m = mat(1.0, 1.0, 0.05, 0.0);
            let wo = [0.0, 0.0, 1.0];
            let (mut e, n, k) = (0.0f64, 300, 16);
            for (u1, u2) in grid(n) {
                for j in 0..k {
                    let uc = (j as f32 + 0.5) / k as f32;
                    if let Some(s) = m.sample_with(wo, u1, u2, uc, false) {
                        e += (s.f[0] * s.wi[2] / s.pdf) as f64;
                    }
                }
            }
            e / (k * n * n) as f64
        };
        assert!(
            smooth > 0.99,
            "near-smooth conductor should be lossless: {smooth}"
        );
    }

    /// With Kulla–Conty compensation the rough conductor conserves energy: the
    /// white furnace holds for rough metals, not only for diffuse surfaces.
    #[test]
    fn compensated_rough_conductor_is_white() {
        for &mu in &[1.0f32, 0.5, 0.2] {
            let e = albedo(&mat(1.0, 1.0, 1.0, 0.0), mu);
            assert!((e - 1.0).abs() < 0.03, "mu {mu}: compensated albedo {e}");
        }
    }
}

/// Unpolarised Fresnel reflectance of a smooth dielectric interface. `cos_i` is
/// the cosine of the incident angle on the incident side (in `[0, 1]`), and
/// `eta = n_t / n_i`. Returns 1 for total internal reflection.
pub fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let r_parl = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let r_perp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    0.5 * (r_parl * r_parl + r_perp * r_perp)
}

/// Smooth dielectric interface: choose reflection with probability `R`, else
/// refraction, with `uc` in `[0, 1)`. `wo` is in the local shading frame (z > 0,
/// on the side the ray came from). `eta = n_t / n_i`.
///
/// The sample weight `f · |cos| / pdf` is 1 for reflection and `1 / eta²` for
/// refraction (radiance transport). The factors from entering and leaving a
/// closed glass object cancel.
pub fn glass_sample(wo: Vec3, eta: f32, uc: f32) -> Option<BsdfSample> {
    let cos_i = wo[2];
    if cos_i <= 0.0 {
        return None;
    }
    let r = fresnel_dielectric(cos_i, eta);
    if uc < r {
        let wi = [-wo[0], -wo[1], wo[2]];
        return Some(BsdfSample {
            wi,
            f: [r / cos_i; 3],
            pdf: r,
        });
    }
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let t = 1.0 - r;
    let wi = [-wo[0] / eta, -wo[1] / eta, -cos_t];
    Some(BsdfSample {
        wi,
        f: [t / (eta * eta * cos_t); 3],
        pdf: t,
    })
}

#[cfg(test)]
mod glass_tests {
    use super::*;

    #[test]
    fn normal_incidence_reflectance_is_f0() {
        // F0 = ((n - 1) / (n + 1))² = 0.04 for glass with n = 1.5, from either side.
        assert!((fresnel_dielectric(1.0, 1.5) - 0.04).abs() < 1e-5);
        assert!((fresnel_dielectric(1.0, 1.0 / 1.5) - 0.04).abs() < 1e-5);
    }

    #[test]
    fn total_internal_reflection_from_inside() {
        // From glass (eta = 1/1.5) at a grazing angle, everything reflects.
        assert_eq!(fresnel_dielectric(0.3, 1.0 / 1.5), 1.0);
        assert!(glass_sample([0.0, 0.0, 1.0], 1.0 / 1.5, 0.5).is_some());
        let wo = [0.6f32, 0.0, 0.8];
        // Near-grazing from inside: the refraction branch is unavailable.
        let grazing = [0.99f32, 0.0, 0.141];
        assert!(glass_sample(grazing, 1.0 / 1.5, 0.9999).is_some());
        assert!(glass_sample(wo, 1.0 / 1.5, 0.99).is_some());
    }

    #[test]
    fn refraction_obeys_snell() {
        let eta = 1.5f32;
        let wo = [0.6f32, 0.0, 0.8];
        let s = glass_sample(wo, eta, 0.9999).unwrap();
        assert!(
            s.wi[2] < 0.0,
            "transmitted direction goes through the surface"
        );
        let sin_i = (1.0 - wo[2] * wo[2]).sqrt();
        let sin_t = (1.0 - s.wi[2] * s.wi[2]).sqrt();
        assert!(
            (eta * sin_t - sin_i).abs() < 1e-4,
            "{} vs {}",
            eta * sin_t,
            sin_i
        );
    }

    #[test]
    fn expected_weight_is_reflection_plus_scaled_transmission() {
        // Over the sample distribution, E[f·|cos|/pdf] = R·1 + (1 - R)·(1/eta²).
        let eta = 1.5f32;
        let wo = [0.0f32, 0.6, 0.8];
        let r = fresnel_dielectric(wo[2], eta);
        let n = 10_000;
        let mut sum = 0.0f64;
        for i in 0..n {
            let uc = (i as f32 + 0.5) / n as f32;
            let s = glass_sample(wo, eta, uc).unwrap();
            sum += (s.f[0] * s.wi[2].abs() / s.pdf) as f64;
        }
        let mean = sum / n as f64;
        let expected = r as f64 + (1.0 - r as f64) / (eta * eta) as f64;
        assert!((mean - expected).abs() < 1e-3, "{mean} vs {expected}");
    }
}
