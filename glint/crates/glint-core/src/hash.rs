//! Integer hashes used for decorrelated randomness. These are CPU reference
//! implementations of the WGSL functions in `wgsl/common/hash.wgsl`; the shader
//! test harness compares the two bit-for-bit.

/// PCG-RXS-M-XS 32-bit hash.
///
/// Source: M. Jarzynski & M. Olano, "Hash Functions for GPU Rendering",
/// JCGT 9(3), 2020 (recommended general-purpose GPU hash), derived from
/// M. E. O'Neill, "PCG: A Family of Simple Fast Space-Efficient Statistically
/// Good Algorithms for Random Number Generation", 2014.
#[inline]
pub fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Map a `u32` to a float in `[0, 1)` using the top 24 bits (exactly
/// representable in f32, so CPU and GPU agree bit-for-bit).
#[inline]
pub fn u32_to_unit_f32(x: u32) -> f32 {
    (x >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg_known_values() {
        // Regression anchors (computed once, must never change: determinism).
        assert_eq!(pcg_hash(0), 129_708_002);
        assert_ne!(pcg_hash(1), pcg_hash(2));
    }

    #[test]
    fn unit_float_range() {
        assert_eq!(u32_to_unit_f32(0), 0.0);
        assert!(u32_to_unit_f32(u32::MAX) < 1.0);
    }

    #[test]
    fn pcg_rough_uniformity() {
        // 16 buckets, 64k samples: each bucket should be within 5% of mean.
        const N: u32 = 1 << 16;
        let mut buckets = [0u32; 16];
        for i in 0..N {
            buckets[(pcg_hash(i) >> 28) as usize] += 1;
        }
        let mean = N / 16;
        for b in buckets {
            assert!(b.abs_diff(mean) < mean / 20, "bucket {b} vs mean {mean}");
        }
    }
}
