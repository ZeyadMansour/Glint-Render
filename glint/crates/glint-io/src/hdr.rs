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

/// Decode Radiance `.hdr` bytes (e.g. a file picked in the browser) into width, height and
/// row-major linear RGB.
pub fn decode_hdr_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<[f32; 3]>), crate::IoError> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Hdr)?.to_rgb32f();
    let (w, h) = img.dimensions();
    Ok((w, h, img.pixels().map(|p| p.0).collect()))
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

    #[test]
    fn decode_from_bytes_matches_file_reader() {
        let env = EnvMap::procedural_sky(32, 16, [0.3, 0.8, 0.1], 10.0);
        let path = std::env::temp_dir().join("glint-env-bytes-test.hdr");
        write_hdr(&path, &env).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let (w, h, rgb) = decode_hdr_rgb(&bytes).unwrap();
        assert_eq!((w, h), (32, 16));
        assert_eq!(rgb, read_hdr(&path).unwrap().rgb);
        assert!(decode_hdr_rgb(b"not an hdr").is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn web_env_maps_decode() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../web/public/env");
        for name in ["studio", "sunset", "overcast"] {
            let bytes = std::fs::read(dir.join(format!("{name}.hdr"))).unwrap();
            let (w, h, rgb) = decode_hdr_rgb(&bytes).unwrap();
            assert_eq!((w, h), (512, 256), "{name}");
            assert!(glint_core::envmap::has_light(&rgb), "{name}");
        }
    }
}
