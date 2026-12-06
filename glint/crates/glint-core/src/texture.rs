//! Texture helpers shared by the scene and the GPU upload: mip-chain generation.

/// Number of mip levels for a square texture of edge `size` (down to 1×1).
pub fn mip_levels(size: u32) -> u32 {
    32 - size.max(1).leading_zeros()
}

/// Box-filtered mip chain of one RGBA8 layer of edge `size`. Level 0 is a copy of
/// the input. Each level averages 2×2 texels of the level above (byte space; a
/// linear-light average would be more accurate for sRGB data, noted in the docs).
pub fn mip_chain(layer: &[u8], size: u32) -> Vec<Vec<u8>> {
    let mut levels = vec![layer.to_vec()];
    let mut s = size as usize;
    while s > 1 {
        let half = s / 2;
        let prev = levels.last().unwrap();
        let mut next = vec![0u8; half * half * 4];
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |xx: usize, yy: usize| prev[(yy * s + xx) * 4 + c] as u32;
                    let sum = at(2 * x, 2 * y)
                        + at(2 * x + 1, 2 * y)
                        + at(2 * x, 2 * y + 1)
                        + at(2 * x + 1, 2 * y + 1);
                    next[(y * half + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        levels.push(next);
        s = half;
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_count_and_averages() {
        assert_eq!(mip_levels(1024), 11);
        assert_eq!(mip_levels(1), 1);
        // 2x2 checker of 0 and 200: the single 1x1 level averages to 100.
        let layer: Vec<u8> = [
            0u8, 0, 0, 255, 200, 200, 200, 255, 200, 200, 200, 255, 0, 0, 0, 255,
        ]
        .to_vec();
        let chain = mip_chain(&layer, 2);
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[1][0], 100);
        assert_eq!(chain[1][3], 255);
    }
}
