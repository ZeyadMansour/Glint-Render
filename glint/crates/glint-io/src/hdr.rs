//! Radiance HDR (RGBE) environment maps (M2). Decoding and encoding come from the
//! `image` crate (MIT/Apache). Only equirectangular maps are meaningful here: the
//! file is read as linear RGB, and its width/height define the texel grid.

use std::path::Path;

use glint_core::envmap::EnvMap;

/// Read a Radiance `.hdr` file as an environment map.
pub fn read_hdr(path: impl AsRef<Path>) -> Result<EnvMap, crate::IoError> {
    let img = image::ImageReader::open(path)?.decode()?.to_rgb32f();
    let (w, h) = img.dimensions();
    let rgb: Vec<[f32; 3]> = img.pixels().map(|p| p.0).collect();
    Ok(EnvMap::new(w, h, rgb))
}

/// Write an environment map as a Radiance `.hdr` file (linear RGB).
pub fn write_hdr(path: impl AsRef<Path>, env: &EnvMap) -> Result<(), crate::IoError> {
    use image::codecs::hdr::HdrEncoder;
    let file = std::fs::File::create(path)?;
    let encoder = HdrEncoder::new(std::io::BufWriter::new(file));
    let pixels: Vec<image::Rgb<f32>> = env.rgb.iter().map(|c| image::Rgb(*c)).collect();
    encoder
        .encode(&pixels, env.width as usize, env.height as usize)
        .map_err(|e| crate::IoError::Format(e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_round_trip_preserves_radiance_roughly() {
        let env = EnvMap::procedural_sky(64, 32, [0.2, 0.9, 0.3], 20.0);
        let path = std::env::temp_dir().join("glint-env-test.hdr");
        write_hdr(&path, &env).unwrap();
        let back = read_hdr(&path).unwrap();
        assert_eq!((back.width, back.height), (64, 32));
        // RGBE stores ~8 bits of mantissa per channel: relative error of a few percent.
        let mut worst = 0.0f32;
        for (a, b) in env.rgb.iter().zip(&back.rgb) {
            for c in 0..3 {
                worst = worst.max((a[c] - b[c]).abs() / a[c].max(0.05));
            }
        }
        assert!(worst < 0.05, "worst relative error {worst}");
        let _ = std::fs::remove_file(path);
    }
}
