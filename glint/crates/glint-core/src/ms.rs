//! Multiple-scattering energy compensation tables (Kulla & Conty, "Revisiting
//! Physically Based Shading at Imageworks", SIGGRAPH 2017 course notes).
//!
//! `E(μ, r)` is the single-scattering directional albedo of the unit-Fresnel GGX
//! lobe (alpha = r²) and `Ē(r) = 2∫E(μ)μ dμ` its cosine-weighted average. Both are
//! computed once, on the CPU, from the same model the shader evaluates; the GPU
//! receives them as a uniform table (see `wgsl/common/bsdf.wgsl`).
//!
//! Table layout (flat, `MS_RES` = 32): `e[r_index * MS_RES + mu_index]`, then
//! `eavg[r_index]`. Both axes sample `[0, 1]` uniformly, endpoints included.

use std::sync::OnceLock;

use crate::bsdf::Bsdf;

/// Table resolution along each axis.
pub const MS_RES: usize = 32;
/// Quadrature samples per axis for each table entry (stratified).
const QUAD_N: usize = 32;
/// Lobe-selection strata per entry (the estimator is stratified over `uc`).
const QUAD_K: usize = 8;

/// Directional-albedo tables for energy compensation.
#[derive(Debug, Clone, PartialEq)]
pub struct MsTable {
    /// `E(μ, r)`, row-major by roughness then `μ`.
    pub e: Vec<f32>,
    /// `Ē(r)` per roughness row.
    pub eavg: Vec<f32>,
}

impl MsTable {
    /// Compute the tables (about 10 M BSDF evaluations; a few tenths of a second in release).
    pub fn build() -> Self {
        let mut e = vec![0.0f32; MS_RES * MS_RES];
        let mut eavg = vec![0.0f32; MS_RES];
        for i in 0..MS_RES {
            let roughness = i as f32 / (MS_RES - 1) as f32;
            let bsdf = Bsdf {
                albedo: [1.0; 3],
                metallic: 1.0,
                roughness,
                specular: 0.0,
            };
            for j in 0..MS_RES {
                let mu = (j as f32 / (MS_RES - 1) as f32).max(1e-3);
                e[i * MS_RES + j] = directional_albedo(&bsdf, mu) as f32;
            }
            // Trapezoidal ∫ E(μ) μ dμ over the μ grid, times two.
            let mut acc = 0.0f64;
            for j in 0..MS_RES - 1 {
                let (m0, m1) = (
                    j as f64 / (MS_RES - 1) as f64,
                    (j + 1) as f64 / (MS_RES - 1) as f64,
                );
                let f0 = e[i * MS_RES + j] as f64 * m0;
                let f1 = e[i * MS_RES + j + 1] as f64 * m1;
                acc += 0.5 * (f0 + f1) * (m1 - m0);
            }
            eavg[i] = (2.0 * acc) as f32;
        }
        Self { e, eavg }
    }

    /// Bilinear `E(μ, r)` (μ = cos θ_o clamped to [0,1], r roughness in [0,1]).
    pub fn lookup_e(&self, mu: f32, roughness: f32) -> f32 {
        let (x, fx) = axis(mu);
        let (y, fy) = axis(roughness);
        let at = |yy: usize, xx: usize| self.e[yy * MS_RES + xx];
        let top = at(y, x) * (1.0 - fx) + at(y, x + 1) * fx;
        let bot = at(y + 1, x) * (1.0 - fx) + at(y + 1, x + 1) * fx;
        top * (1.0 - fy) + bot * fy
    }

    /// Linear `Ē(r)`.
    pub fn lookup_eavg(&self, roughness: f32) -> f32 {
        let (y, fy) = axis(roughness);
        self.eavg[y] * (1.0 - fy) + self.eavg[y + 1] * fy
    }

    /// Flatten to `vec4` entries for the GPU uniform (E table, then Ē, padded).
    pub fn to_vec4(&self) -> Vec<[f32; 4]> {
        let mut flat: Vec<f32> = self.e.iter().chain(self.eavg.iter()).copied().collect();
        while !flat.len().is_multiple_of(4) {
            flat.push(0.0);
        }
        flat.as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect()
    }
}

/// Index and fraction for a value in `[0, 1]`, clamped so `index + 1` is valid.
fn axis(v: f32) -> (usize, f32) {
    let t = v.clamp(0.0, 1.0) * (MS_RES - 1) as f32;
    let i = (t.floor() as usize).min(MS_RES - 2);
    (i, t - i as f32)
}

/// Stratified estimate of `E(μ) = ∫ f cos dω` with the sampling strategy
/// (lobe selection stratified over `uc`, as the estimator requires).
fn directional_albedo(bsdf: &Bsdf, mu: f32) -> f64 {
    let wo = [(1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu];
    let (mut sum, n) = (0.0f64, QUAD_N);
    for a in 0..n {
        for b in 0..n {
            let u1 = (a as f32 + 0.5) / n as f32;
            let u2 = (b as f32 + 0.5) / n as f32;
            for c in 0..QUAD_K {
                let uc = (c as f32 + 0.5) / QUAD_K as f32;
                if let Some(s) = bsdf.sample_with(wo, u1, u2, uc, false) {
                    sum += (s.f[0] * s.wi[2] / s.pdf) as f64;
                }
            }
        }
    }
    sum / (n * n * QUAD_K) as f64
}

/// The shared tables, computed on first use.
pub fn table() -> &'static MsTable {
    static TABLE: OnceLock<MsTable> = OnceLock::new();
    TABLE.get_or_init(MsTable::build)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_and_rough_endpoints() {
        let t = table();
        // Smooth conductors are nearly lossless; rough ones lose energy.
        assert!(t.lookup_e(1.0, 0.0) > 0.98, "{}", t.lookup_e(1.0, 0.0));
        assert!(t.lookup_e(1.0, 1.0) < 0.4 && t.lookup_e(1.0, 1.0) > 0.2);
        // Ē is in (0, 1) and decreases with roughness.
        assert!(t.lookup_eavg(0.0) > t.lookup_eavg(1.0));
        assert!((0.0..1.0).contains(&t.lookup_eavg(0.5)));
    }

    #[test]
    fn lookup_matches_grid_points() {
        let t = table();
        let (i, j) = (7usize, 19usize);
        let r = i as f32 / (MS_RES - 1) as f32;
        let mu = j as f32 / (MS_RES - 1) as f32;
        assert!((t.lookup_e(mu, r) - t.e[i * MS_RES + j]).abs() < 1e-6);
    }
}
