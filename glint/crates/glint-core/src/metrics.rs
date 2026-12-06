//! Image error metrics on linear RGB images (`&[f32]`, 3 per pixel,
//! row-major). All take `(test, reference)`.
//!
//! FLIP (brief §11) is not yet implemented; it is scheduled with the
//! regression gate in M2.

/// Epsilon in the relative-MSE denominator, as in Rousselle et al. 2011
/// ("Adaptive Sampling and Reconstruction using Greedy Error Minimization").
pub const REL_MSE_EPSILON: f32 = 1e-2;
/// SSIM window edge (uniform window), pixels.
pub const SSIM_WINDOW: usize = 7;

/// Mean squared error over all channels.
pub fn mse(test: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(test.len(), reference.len());
    test.iter()
        .zip(reference)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum::<f64>()
        / test.len().max(1) as f64
}

/// Root mean squared error.
pub fn rmse(test: &[f32], reference: &[f32]) -> f64 {
    mse(test, reference).sqrt()
}

/// Relative MSE: mean of `(t-r)² / (r² + ε)`.
pub fn rel_mse(test: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(test.len(), reference.len());
    test.iter()
        .zip(reference)
        .map(|(a, b)| ((a - b) as f64).powi(2) / ((*b as f64).powi(2) + REL_MSE_EPSILON as f64))
        .sum::<f64>()
        / test.len().max(1) as f64
}

/// PSNR in dB for signal peak `peak` (use 1.0 for display-referred images).
pub fn psnr(test: &[f32], reference: &[f32], peak: f64) -> f64 {
    let m = mse(test, reference);
    if m == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (peak * peak / m).log10()
    }
}

/// Mean SSIM (Wang et al. 2004) on luminance, uniform [`SSIM_WINDOW`]²
/// windows, `K1 = 0.01`, `K2 = 0.03`, dynamic range `peak`. Inputs are
/// clamped to `[0, peak]`.
pub fn ssim(test: &[f32], reference: &[f32], width: usize, height: usize, peak: f64) -> f64 {
    assert_eq!(test.len(), width * height * 3);
    assert_eq!(reference.len(), test.len());
    let luma = |img: &[f32]| -> Vec<f64> {
        img.as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                let c = |v: f32| (v as f64).clamp(0.0, peak);
                0.2126 * c(p[0]) + 0.7152 * c(p[1]) + 0.0722 * c(p[2])
            })
            .collect()
    };
    let (a, b) = (luma(test), luma(reference));
    let (c1, c2) = ((0.01 * peak).powi(2), (0.03 * peak).powi(2));
    let w = SSIM_WINDOW;
    if width < w || height < w {
        return f64::NAN;
    }
    let n = (w * w) as f64;
    let (mut sum, mut cnt) = (0.0, 0usize);
    for y in 0..=height - w {
        for x in 0..=width - w {
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for j in 0..w {
                for i in 0..w {
                    let k = (y + j) * width + x + i;
                    sa += a[k];
                    sb += b[k];
                    saa += a[k] * a[k];
                    sbb += b[k] * b[k];
                    sab += a[k] * b[k];
                }
            }
            let (ma, mb) = (sa / n, sb / n);
            let (va, vb, cov) = (saa / n - ma * ma, sbb / n - mb * mb, sab / n - ma * mb);
            sum += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            cnt += 1;
        }
    }
    sum / cnt as f64
}

/// Mean over the image of each channel: `[r, g, b]`.
pub fn mean_rgb(img: &[f32]) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    for p in img.as_chunks::<3>().0.iter() {
        for c in 0..3 {
            s[c] += p[c] as f64;
        }
    }
    let n = (img.len() / 3).max(1) as f64;
    s.map(|v| v / n)
}

/// Downsample to a `grid × grid` image of block means (RGB), used to compare
/// images at a noise level where per-pixel comparison is meaningless.
pub fn block_means(img: &[f32], width: usize, height: usize, grid: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; grid * grid * 3];
    let mut cnt = vec![0u32; grid * grid];
    for y in 0..height {
        for x in 0..width {
            let b = (y * grid / height) * grid + x * grid / width;
            cnt[b] += 1;
            for c in 0..3 {
                out[b * 3 + c] += img[(y * width + x) * 3 + c];
            }
        }
    }
    for b in 0..grid * grid {
        for c in 0..3 {
            out[b * 3 + c] /= cnt[b].max(1) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_images() {
        let a: Vec<f32> = (0..16 * 16 * 3).map(|i| (i % 7) as f32 / 7.0).collect();
        assert_eq!(mse(&a, &a), 0.0);
        assert_eq!(rel_mse(&a, &a), 0.0);
        assert!(psnr(&a, &a, 1.0).is_infinite());
        assert!((ssim(&a, &a, 16, 16, 1.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn known_values() {
        let a = vec![0.0f32; 12];
        let b = vec![0.5f32; 12];
        assert!((rmse(&a, &b) - 0.5).abs() < 1e-12);
        assert!((psnr(&a, &b, 1.0) - 6.0206).abs() < 1e-3);
        assert!(ssim(&a, &b, 2, 2, 1.0).is_nan());
        let g = vec![0.5f32; 8 * 8 * 3];
        let z = vec![0.0f32; 8 * 8 * 3];
        assert!(ssim(&g, &z, 8, 8, 1.0) < 0.01);
    }

    #[test]
    fn block_means_average() {
        let img: Vec<f32> = (0..4 * 4).flat_map(|i| [i as f32; 3]).collect();
        let b = block_means(&img, 4, 4, 2);
        assert_eq!(&b[..3], &[2.5; 3]); // mean of 0,1,4,5
    }
}
