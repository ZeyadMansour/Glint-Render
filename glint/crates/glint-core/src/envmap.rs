//! Environment maps (HDRI) with importance sampling (M2).
//!
//! The map is equirectangular: texel `(i, j)` covers `u = (i+½)/W`, `v = (j+½)/H`
//! with `φ = 2πu`, `θ = πv` from the +y axis, and direction
//! `(sinθ cosφ, cosθ, sinθ sinφ)`. Radiance is piecewise constant per texel.
//!
//! Sampling is a 2-D piecewise-constant distribution over texels, weighted by
//! `lum · sinθ`. Its density in solid angle is `p_ω(dir) = lum_ij / (F · 2π²)`
//! with `F = Σ lum·sinθ / (WH)`: finite at the poles, and exactly the density used
//! by sampling, so MIS weights are consistent. The GPU reads the same flat float
//! layout (see [`EnvMap::to_floats`]).
//!
//! Source: Pharr, Jakob & Humphreys, "Physically Based Rendering" 4th ed. §13.6
//! (piecewise-constant 2-D distributions).

use std::f32::consts::PI;

use crate::math::*;

/// Luminance weights (Rec.709).
pub fn luminance(c: Vec3) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Equirectangular environment map with sampling distributions.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvMap {
    /// Width in texels (φ direction).
    pub width: u32,
    /// Height in texels (θ direction).
    pub height: u32,
    /// Linear RGB radiance, row-major (`j * width + i`).
    pub rgb: Vec<Vec3>,
    /// Normalisation `F = Σ lum·sinθ / (WH)`.
    pub f: f32,
    /// Marginal CDF over rows, `height + 1` entries.
    pub marginal: Vec<f32>,
    /// Conditional CDFs per row, `height` rows of `width + 1` entries.
    pub conditional: Vec<f32>,
}

/// Direction of equirect coordinates `(u, v)`.
pub fn dir_from_uv(u: f32, v: f32) -> Vec3 {
    let (phi, theta) = (2.0 * PI * u, PI * v);
    let s = theta.sin();
    [s * phi.cos(), theta.cos(), s * phi.sin()]
}

/// Equirect coordinates of a unit direction (`u` in [0,1), `v` in [0,1]).
pub fn uv_from_dir(d: Vec3) -> (f32, f32) {
    let v = d[1].clamp(-1.0, 1.0).acos() / PI;
    let mut u = d[2].atan2(d[0]) / (2.0 * PI);
    if u < 0.0 {
        u += 1.0;
    }
    (u.min(0.999_999), v)
}

/// Box-filter an equirectangular image down by the smallest integer factor that brings its
/// width to at most `max_width` texels (phones cannot hold 8K maps). Returns the input unchanged
/// when it already fits. Sizes are in texels; `rgb` is row-major linear radiance.
pub fn downsample_rgb(
    width: u32,
    height: u32,
    rgb: Vec<Vec3>,
    max_width: u32,
) -> (u32, u32, Vec<Vec3>) {
    let factor = width.div_ceil(max_width.max(1)).max(1);
    if factor == 1 {
        return (width, height, rgb);
    }
    let (w, h) = ((width / factor).max(1), (height / factor).max(1));
    let mut out = Vec::with_capacity((w * h) as usize);
    let inv = 1.0 / (factor * factor) as f32;
    for j in 0..h {
        for i in 0..w {
            let mut acc = [0.0f32; 3];
            for dy in 0..factor {
                for dx in 0..factor {
                    let (x, y) = (
                        (i * factor + dx).min(width - 1),
                        (j * factor + dy).min(height - 1),
                    );
                    let c = rgb[(y * width + x) as usize];
                    acc = [acc[0] + c[0], acc[1] + c[1], acc[2] + c[2]];
                }
            }
            out.push([acc[0] * inv, acc[1] * inv, acc[2] * inv]);
        }
    }
    (w, h, out)
}

/// Turn an equirectangular image around the vertical (+y) axis by `degrees` (whole texel
/// columns) and scale its radiance by `intensity`.
pub fn rotate_scale_rgb(
    width: u32,
    height: u32,
    rgb: &[Vec3],
    degrees: f32,
    intensity: f32,
) -> Vec<Vec3> {
    let (w, h) = (width as usize, height as usize);
    let shift = ((degrees / 360.0).rem_euclid(1.0) * w as f32).round() as usize % w.max(1);
    let k = intensity.max(0.0);
    let mut out = vec![[0.0f32; 3]; w * h];
    for j in 0..h {
        for i in 0..w {
            let c = rgb[j * w + i];
            out[j * w + (i + shift) % w] = [c[0] * k, c[1] * k, c[2] * k];
        }
    }
    out
}

/// Whether an image carries any light that can be importance sampled (finite, non-negative
/// luminance with a positive total). [`EnvMap::new`] panics otherwise.
pub fn has_light(rgb: &[Vec3]) -> bool {
    let mut total = 0.0f32;
    for c in rgb {
        if !(c[0].is_finite() && c[1].is_finite() && c[2].is_finite()) {
            return false;
        }
        total += luminance(*c).max(0.0);
    }
    total > 0.0
}

impl EnvMap {
    /// Build from linear RGB texels (`width * height`). Panics if the map is black
    /// (no light to sample): callers should use a constant environment instead.
    pub fn new(width: u32, height: u32, rgb: Vec<Vec3>) -> Self {
        assert_eq!(rgb.len(), (width * height) as usize);
        let (w, h) = (width as usize, height as usize);
        let weight = |j: usize, i: usize| {
            let theta = PI * (j as f32 + 0.5) / h as f32;
            let _ = i;
            luminance(rgb[j * w + i]).max(0.0) * theta.sin()
        };
        let row_sums: Vec<f32> = (0..h).map(|j| (0..w).map(|i| weight(j, i)).sum()).collect();
        let total: f32 = row_sums.iter().sum();
        assert!(total > 0.0, "environment map is black");
        let f = total / (w * h) as f32;

        let mut marginal = vec![0.0f32; h + 1];
        for (j, &rs) in row_sums.iter().enumerate() {
            marginal[j + 1] = marginal[j] + rs / total;
        }
        let mut conditional = vec![0.0f32; h * (w + 1)];
        for (j, &row_sum) in row_sums.iter().enumerate() {
            let base = j * (w + 1);
            for i in 0..w {
                conditional[base + i + 1] =
                    conditional[base + i] + weight(j, i) / row_sum.max(f32::MIN_POSITIVE);
            }
            // Pin the last entry exactly to 1 so rounding cannot leave a gap.
            conditional[base + w] = 1.0;
        }
        marginal[h] = 1.0;
        Self {
            width,
            height,
            rgb,
            f,
            marginal,
            conditional,
        }
    }

    /// Texel index for a direction (piecewise-constant lookup).
    pub fn texel(&self, d: Vec3) -> (usize, usize) {
        let (u, v) = uv_from_dir(d);
        let i = ((u * self.width as f32) as usize).min(self.width as usize - 1);
        let j = ((v * self.height as f32) as usize).min(self.height as usize - 1);
        (i, j)
    }

    /// Radiance seen along `d`.
    pub fn radiance(&self, d: Vec3) -> Vec3 {
        let (i, j) = self.texel(d);
        self.rgb[j * self.width as usize + i]
    }

    /// Solid-angle density of [`EnvMap::sample`] in direction `d`.
    pub fn pdf(&self, d: Vec3) -> f32 {
        let (i, j) = self.texel(d);
        let lum = luminance(self.rgb[j * self.width as usize + i]).max(0.0);
        lum / (self.f * 2.0 * PI * PI)
    }

    /// Sample a direction proportional to `lum·sinθ`. Returns `(dir, pdf_ω, radiance)`.
    pub fn sample(&self, u1: f32, u2: f32) -> (Vec3, f32, Vec3) {
        let w = self.width as usize;
        let h = self.height as usize;
        let j = search(&self.marginal[..=h], u1).min(h - 1);
        let eta = remap(u1, self.marginal[j], self.marginal[j + 1]);
        let row = &self.conditional[j * (w + 1)..(j + 1) * (w + 1)];
        let i = search(row, u2).min(w - 1);
        let xi = remap(u2, row[i], row[i + 1]);
        let u = (i as f32 + xi) / self.width as f32;
        let v = (j as f32 + eta) / self.height as f32;
        let dir = dir_from_uv(u, v);
        let rgb = self.rgb[j * w + i];
        (dir, self.pdf(dir), rgb)
    }

    /// Flat float layout for the GPU (one `vec4` buffer, read as floats):
    /// header `[W, H, cdf_base, F]`, then per texel `[r, g, b, lum]` from float 4,
    /// then the marginal CDF at `cdf_base`, then the conditional CDFs.
    pub fn to_floats(&self) -> Vec<f32> {
        let (w, h) = (self.width as usize, self.height as usize);
        let cdf_base = 4 + 4 * w * h;
        let mut out = vec![0.0f32; cdf_base + (h + 1) + h * (w + 1)];
        out[0] = self.width as f32;
        out[1] = self.height as f32;
        out[2] = cdf_base as f32;
        out[3] = self.f;
        for (p, c) in self.rgb.iter().enumerate() {
            let o = 4 + 4 * p;
            out[o..o + 3].copy_from_slice(c);
            out[o + 3] = luminance(*c).max(0.0);
        }
        out[cdf_base..cdf_base + h + 1].copy_from_slice(&self.marginal);
        out[cdf_base + h + 1..].copy_from_slice(&self.conditional);
        out
    }

    /// A procedural clear sky with a sun disc (linear radiance). `sun` is the
    /// direction towards the sun; `sun_radiance` its radiance; the sky is brighter
    /// near the horizon and bluer overhead. Used by the demo and tests.
    pub fn procedural_sky(width: u32, height: u32, sun: Vec3, sun_radiance: f32) -> Self {
        let sun = normalize(sun);
        let mut rgb = Vec::with_capacity((width * height) as usize);
        for j in 0..height {
            for i in 0..width {
                let d = dir_from_uv(
                    (i as f32 + 0.5) / width as f32,
                    (j as f32 + 0.5) / height as f32,
                );
                let up = d[1].max(0.0);
                let sky = [0.35 + 0.25 * (1.0 - up), 0.55 + 0.2 * (1.0 - up), 0.9];
                let cos_sun = dot(d, sun).clamp(-1.0, 1.0);
                let disc = if cos_sun > (0.5f32).to_radians().cos() {
                    sun_radiance
                } else {
                    0.0
                };
                rgb.push([
                    sky[0] * 0.3 + disc,
                    sky[1] * 0.3 + disc,
                    sky[2] * 0.3 + disc,
                ]);
            }
        }
        Self::new(width, height, rgb)
    }
}

/// Largest index `k` in `cdf[..n]` with `cdf[k] <= u` (cdf non-decreasing, cdf[0] = 0).
fn search(cdf: &[f32], u: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = cdf.len() - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if cdf[mid] <= u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn remap(u: f32, lo: f32, hi: f32) -> f32 {
    if hi > lo {
        ((u - lo) / (hi - lo)).clamp(0.0, 0.999_999)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uv_round_trip() {
        for &(u, v) in &[(0.1f32, 0.2f32), (0.5, 0.5), (0.9, 0.95)] {
            let d = dir_from_uv(u, v);
            let (u2, v2) = uv_from_dir(d);
            assert!(
                (u - u2).abs() < 1e-4 && (v - v2).abs() < 1e-4,
                "{u} {v} -> {u2} {v2}"
            );
        }
    }

    /// The density integrates to one over the sphere (texel-wise sum).
    #[test]
    fn pdf_is_normalised() {
        let env = EnvMap::procedural_sky(64, 32, [0.3, 0.6, 0.4], 50.0);
        let mut sum = 0.0f64;
        for j in 0..env.height {
            for i in 0..env.width {
                let u = (i as f32 + 0.5) / env.width as f32;
                let v = (j as f32 + 0.5) / env.height as f32;
                let theta = PI * v;
                // dω of a texel: (2π/W)·(π/H)·sinθ.
                let dw = (2.0 * PI / env.width as f32) * (PI / env.height as f32) * theta.sin();
                sum += (env.pdf(dir_from_uv(u, v)) * dw) as f64;
            }
        }
        assert!((sum - 1.0).abs() < 1e-3, "∫pdf = {sum}");
    }

    /// Importance sampling is unbiased: mean of radiance / pdf equals the integral
    /// of radiance over the sphere, estimated on a fine texel grid.
    #[test]
    fn importance_estimator_is_unbiased() {
        let env = EnvMap::procedural_sky(48, 24, [0.0, 0.8, 0.6], 30.0);
        let mut exact = [0.0f64; 3];
        for j in 0..env.height {
            for i in 0..env.width {
                let v = (j as f32 + 0.5) / env.height as f32;
                let dw = (2.0 * PI / env.width as f32) * (PI / env.height as f32) * (PI * v).sin();
                let c = env.rgb[(j * env.width + i) as usize];
                for k in 0..3 {
                    exact[k] += (c[k] * dw) as f64;
                }
            }
        }
        let n = 400_000;
        let mut est = [0.0f64; 3];
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32
        };
        for _ in 0..n {
            let (u1, u2) = (next(), next());
            let (_d, pdf, c) = env.sample(u1, u2);
            for k in 0..3 {
                est[k] += (c[k] / pdf) as f64;
            }
        }
        for k in 0..3 {
            let e = est[k] / n as f64;
            assert!(
                (e - exact[k]).abs() < 0.02 * exact[k],
                "channel {k}: {e} vs {}",
                exact[k]
            );
        }
    }

    #[test]
    fn flat_layout_header() {
        let env = EnvMap::new(4, 2, vec![[1.0, 1.0, 1.0]; 8]);
        let f = env.to_floats();
        assert_eq!(f[0], 4.0);
        assert_eq!(f[1], 2.0);
        assert_eq!(f[2] as usize, 4 + 4 * 8);
        assert_eq!(f[4 + 3], 1.0); // luminance of the first texel
    }

    #[test]
    fn downsample_keeps_mean_radiance() {
        let rgb: Vec<Vec3> = (0..64 * 32).map(|k| [(k % 7) as f32, 1.0, 2.0]).collect();
        let mean = |v: &[Vec3]| v.iter().map(|c| c[0]).sum::<f32>() / v.len() as f32;
        let before = mean(&rgb);
        let (w, h, out) = downsample_rgb(64, 32, rgb, 16);
        assert_eq!((w, h), (16, 8));
        assert!((mean(&out) - before).abs() < 0.05);
    }

    #[test]
    fn rotate_by_full_turn_is_identity_and_scale_applies() {
        let rgb: Vec<Vec3> = (0..8 * 4).map(|k| [k as f32 + 1.0, 0.0, 0.0]).collect();
        assert_eq!(rotate_scale_rgb(8, 4, &rgb, 360.0, 1.0), rgb);
        // A quarter turn of an 8-texel row moves texel 0 two columns right; radiance doubles.
        let quarter = rotate_scale_rgb(8, 4, &rgb, 90.0, 2.0);
        assert_eq!(quarter[2], [2.0, 0.0, 0.0]);
        assert!(!has_light(&[[0.0; 3]; 4]));
        assert!(!has_light(&[[f32::NAN, 0.0, 0.0]]));
    }
}
