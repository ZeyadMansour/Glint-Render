//! # glint-io
//!
//! Asset import/export. M0: resolving an accumulation buffer to 8-bit sRGB and
//! writing PNG. M2 adds glTF 2.0 + extensions and HDRI; M2/M7 add EXR and
//! 16-bit PNG.

pub mod gltf;
pub mod hdr;
pub mod mitsuba;

/// I/O failure.
#[derive(Debug, thiserror::Error)]
pub enum IoError {
    /// Encoder/decoder error.
    #[error("image: {0}")]
    Image(#[from] image::ImageError),
    /// Filesystem error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// Malformed file.
    #[error("format: {0}")]
    Format(String),
    /// Buffer did not match the stated dimensions.
    #[error("buffer has {got} texels, expected {expected}")]
    SizeMismatch {
        /// Texels supplied.
        got: usize,
        /// width * height.
        expected: usize,
    },
}

/// IEC 61966-2-1 sRGB OETF for one channel (CPU twin of `common/color.wgsl`).
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Tone mapping applied before the sRGB encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tonemap {
    /// Clamp linear values to `[0, 1]`.
    Clamp,
    /// ACES filmic curve (Narkowicz 2015 fit of the RRT+ODT), per channel.
    Aces,
    /// AgX (Sobotka), the base look of Blender and three.js. Its output is already
    /// display-encoded, so no sRGB transfer is applied.
    Agx,
}

/// ACES filmic approximation (Narkowicz, "ACES Filmic Tone Mapping Curve", 2015).
pub fn aces_fit(x: f32) -> f32 {
    let x = x.max(0.0);
    (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
}

/// AgX inset matrix (Sobotka; constants as in the Blender and three.js AgX looks).
pub const AGX_INSET: [[f32; 3]; 3] = [
    [0.842_479_1, 0.078_433_6, 0.079_223_75],
    [0.042_328_24, 0.878_468_6, 0.079_166_13],
    [0.042_375_65, 0.078_433_6, 0.879_143],
];
/// AgX outset matrix, the inverse of the inset (checked by a test).
pub const AGX_OUTSET: [[f32; 3]; 3] = [
    [1.196_879, -0.098_020_88, -0.099_029_74],
    [-0.052_896_85, 1.151_903, -0.098_961_18],
    [-0.052_971_64, -0.098_043_45, 1.151_073_7],
];
const AGX_MIN_EV: f32 = -12.473_93;
const AGX_MAX_EV: f32 = 4.026_069;

fn mat_mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    // Row-major matrices as written above: out_r = Σ_c m[r][c] v[c].
    [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

/// AgX display transform of linear RGB: inset, log2 encode over a fixed exposure
/// range, sigmoid contrast fit, outset. Returns display-encoded values in [0, 1].
pub fn agx_display(rgb: [f32; 3]) -> [f32; 3] {
    let v = mat_mul(&AGX_INSET, rgb.map(|c| c.max(0.0)));
    let v = v.map(|c| {
        let log = c.max(1e-10).log2();
        ((log - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV)).clamp(0.0, 1.0)
    });
    let v = v.map(agx_contrast);
    mat_mul(&AGX_OUTSET, v).map(|c| c.clamp(0.0, 1.0))
}

/// Polynomial fit of the AgX default contrast curve on [0, 1].
pub fn agx_contrast(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
        - 0.00232
}

/// As [`resolve_accum_to_srgb8`] with an explicit tone mapping operator.
pub fn resolve_accum_to_srgb8_with(accum: &[[f32; 4]], tm: Tonemap) -> Vec<u8> {
    let mut out = Vec::with_capacity(accum.len() * 4);
    for px in accum {
        let n = px[3].max(1.0);
        let lin = [px[0] / n, px[1] / n, px[2] / n];
        let display: [f32; 3] = match tm {
            Tonemap::Clamp => lin.map(|v| linear_to_srgb(v.clamp(0.0, 1.0))),
            Tonemap::Aces => lin.map(|v| linear_to_srgb(aces_fit(v).clamp(0.0, 1.0))),
            Tonemap::Agx => agx_display(lin),
        };
        for v in display {
            out.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        }
        out.push(255);
    }
    out
}

/// Resolve an accumulation buffer (`rgb` = radiance sum, `a` = sample count)
/// to display-ready 8-bit sRGB RGBA, clamping to `[0,1]` (M0 tone map).
pub fn resolve_accum_to_srgb8(accum: &[[f32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(accum.len() * 4);
    for px in accum {
        let n = px[3].max(1.0);
        for c in &px[..3] {
            let v = linear_to_srgb((c / n).clamp(0.0, 1.0));
            out.push((v * 255.0 + 0.5) as u8);
        }
        out.push(255);
    }
    out
}

/// Write an RGB `f32` image as a little-endian PFM (Portable Float Map).
/// Rows are stored bottom-to-top per the format; `rgb` is top-to-bottom.
pub fn write_pfm(
    path: impl AsRef<std::path::Path>,
    width: u32,
    height: u32,
    rgb: &[f32],
) -> Result<(), IoError> {
    let expected = (width * height) as usize;
    if rgb.len() != expected * 3 {
        return Err(IoError::SizeMismatch {
            got: rgb.len() / 3,
            expected,
        });
    }
    let mut out = format!("PF\n{width} {height}\n-1.0\n").into_bytes();
    for y in (0..height as usize).rev() {
        for v in &rgb[y * width as usize * 3..(y + 1) * width as usize * 3] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// Read a little-endian RGB PFM written by [`write_pfm`] or Mitsuba/numpy
/// tools. Returns `(width, height, rgb top-to-bottom)`.
pub fn read_pfm(path: impl AsRef<std::path::Path>) -> Result<(u32, u32, Vec<f32>), IoError> {
    let data = std::fs::read(path)?;
    let bad = |m: &str| IoError::Format(m.to_owned());
    let mut pos = 0;
    let mut token = || -> Result<String, IoError> {
        while data.get(pos).is_some_and(|c| c.is_ascii_whitespace()) {
            pos += 1;
        }
        let start = pos;
        while data.get(pos).is_some_and(|c| !c.is_ascii_whitespace()) {
            pos += 1;
        }
        String::from_utf8(data[start..pos].to_vec()).map_err(|_| bad("non-utf8 header"))
    };
    if token()? != "PF" {
        return Err(bad("not a 3-channel PFM"));
    }
    let w: u32 = token()?.parse().map_err(|_| bad("width"))?;
    let h: u32 = token()?.parse().map_err(|_| bad("height"))?;
    let scale: f32 = token()?.parse().map_err(|_| bad("scale"))?;
    if scale >= 0.0 {
        return Err(bad("only little-endian PFM (negative scale) is supported"));
    }
    pos += 1; // single whitespace after the header
    let n = (w * h * 3) as usize;
    let body = data
        .get(pos..pos + n * 4)
        .ok_or_else(|| bad("truncated pixel data"))?;
    let flat: Vec<f32> = body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut rgb = Vec::with_capacity(n);
    for y in (0..h as usize).rev() {
        rgb.extend_from_slice(&flat[y * w as usize * 3..(y + 1) * w as usize * 3]);
    }
    Ok((w, h, rgb))
}

/// Write an 8-bit RGBA PNG.
pub fn write_png_rgba8(
    path: impl AsRef<std::path::Path>,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), IoError> {
    let expected = (width * height) as usize;
    if rgba.len() != expected * 4 {
        return Err(IoError::SizeMismatch {
            got: rgba.len() / 4,
            expected,
        });
    }
    image::save_buffer(path, rgba, width, height, image::ColorType::Rgba8)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pfm_round_trip() {
        let dir = std::env::temp_dir().join("glint-pfm-test.pfm");
        let img: Vec<f32> = (0..3 * 2 * 3).map(|i| i as f32 * 0.5).collect();
        write_pfm(&dir, 3, 2, &img).unwrap();
        let (w, h, back) = read_pfm(&dir).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(back, img);
        let _ = std::fs::remove_file(dir);
    }

    #[test]
    fn agx_outset_inverts_inset() {
        // Constants self-check: outset · inset ≈ I.
        let identity = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (r, row) in identity.iter().enumerate() {
            for (c, &want) in row.iter().enumerate() {
                let acc: f32 = (0..3).map(|k| AGX_OUTSET[r][k] * AGX_INSET[k][c]).sum();
                assert!((acc - want).abs() < 2e-3, "[{r}][{c}] = {acc}");
            }
        }
    }

    #[test]
    fn agx_is_monotonic_on_grey_and_bounded() {
        let mut prev = -1.0f32;
        for i in 1..200 {
            let x = i as f32 * 0.05;
            let v = agx_display([x, x, x])[1];
            assert!(
                v >= prev - 1e-4 && (0.0..=1.0).contains(&v),
                "x {x}: {v} after {prev}"
            );
            prev = v;
        }
        // Mid grey (0.18) lands near the middle of the display range, not at an extreme.
        let mid = agx_display([0.18, 0.18, 0.18])[1];
        assert!((0.3..0.7).contains(&mid), "mid grey maps to {mid}");
    }

    #[test]
    fn aces_is_monotonic_and_bounded() {
        assert_eq!(aces_fit(0.0), 0.0);
        let mut prev = -1.0;
        for i in 0..200 {
            let v = aces_fit(i as f32 * 0.05);
            // The raw fit approaches 2.51/2.43 ≈ 1.033; output is clamped to [0, 1] later.
            assert!(v >= prev && v <= 1.04);
            prev = v;
        }
        assert!((aces_fit(1.0) - 0.80).abs() < 0.01, "{}", aces_fit(1.0));
    }

    #[test]
    fn srgb_endpoints() {
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn resolve_divides_by_samples() {
        let out = resolve_accum_to_srgb8(&[[4.0, 0.0, 2.0, 4.0]]);
        assert_eq!(out, vec![255, 0, 188, 255]);
    }
}
