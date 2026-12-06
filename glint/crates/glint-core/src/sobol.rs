//! Sobol low-discrepancy sequence with Owen scrambling (M2 sampler).
//!
//! * Dimension 0 is the van der Corput sequence (bit reversal).
//! * Dimensions 1.. use Sobol direction numbers built from primitive polynomials
//!   over GF(2), found by search at startup (Bratley & Fox 1988 recurrence). The
//!   initial direction numbers `m_i` are odd and deterministic, so the table is
//!   reproducible without a published table. Quality in high dimensions is lower
//!   than with Joe-Kuo's optimised initial values; this is recorded in the docs.
//! * Owen scrambling (Burley 2020, "Practical Hash-based Owen Scrambling") is a
//!   hash of the bit-reversed index, so each pixel and dimension gets an
//!   independent randomisation that keeps the net structure.
//! * Dimensions beyond [`DIMS`] fall back to PCG hashing (see `wgsl/common/rng.wgsl`).
//!
//! Source: I. Sobol 1967; S. Joe & F. Kuo, "Constructing Sobol sequences with
//! better two-dimensional projections", SIAM J. Sci. Comput. 2008 (structure).

/// Sobol dimensions available on the GPU; higher dimensions use hashing.
pub const DIMS: usize = 256;
/// Bits of precision (32 for u32 indices and outputs).
pub const BITS: usize = 32;

/// Direction numbers `V[dim][bit]`, each left-aligned in 32 bits.
pub fn direction_numbers() -> Vec<[u32; BITS]> {
    let mut table = vec![[0u32; BITS]; DIMS];
    for (k, v) in table[0].iter_mut().enumerate() {
        *v = 1u32 << (31 - k);
    }
    let polys = primitive_polynomials(DIMS - 1);
    for (d, &poly) in polys.iter().enumerate() {
        let dim = d + 1;
        let s = 31 - poly.leading_zeros() as usize; // degree
        // Coefficients a_1..a_{s-1}: bit (s - j) of the polynomial.
        let a = |j: usize| (poly >> (s - j)) & 1;
        let mut m = [0u32; BITS + 1];
        for (i, mi) in m.iter_mut().enumerate().take(s.min(BITS) + 1).skip(1) {
            // Deterministic odd initial value below 2^i.
            let seed =
                (dim as u32).wrapping_mul(0x9e37_79b9) ^ (i as u32).wrapping_mul(0x85eb_ca6b);
            *mi = ((seed ^ (seed >> 15)) & ((1u32 << i) - 1)) | 1;
        }
        for i in s + 1..=BITS {
            let mut v = m[i - s] ^ (m[i - s] << s);
            for j in 1..s {
                if a(j) == 1 {
                    v ^= m[i - j] << j;
                }
            }
            m[i] = v;
        }
        for k in 1..=BITS {
            table[dim][k - 1] = m[k] << (BITS - k);
        }
    }
    table
}

/// First `count` primitive polynomials over GF(2) (as bit masks, leading term included),
/// in order of degree then value, excluding the degree-0 constant.
pub fn primitive_polynomials(count: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    let mut degree = 1usize;
    while out.len() < count {
        let lead = 1u32 << degree;
        for low in 0..(1u32 << degree) {
            if low & 1 == 0 {
                continue; // constant term must be 1
            }
            let poly = lead | low;
            if is_primitive(poly, degree) {
                out.push(poly);
                if out.len() == count {
                    break;
                }
            }
        }
        degree += 1;
    }
    out
}

/// `poly` (degree `s`) is primitive iff x has multiplicative order 2^s − 1 modulo it.
fn is_primitive(poly: u32, s: usize) -> bool {
    let period = (1u64 << s) - 1;
    let mut state = 1u32;
    for k in 1..=period {
        // state = state * x mod poly
        state <<= 1;
        if state & (1 << s) != 0 {
            state ^= poly;
        }
        if state == 1 {
            return k == period;
        }
    }
    false
}

/// Sobol point `index` in dimension `dim` (unscrambled), as a u32 fraction of 2^32.
pub fn sobol_u32(table: &[[u32; BITS]], index: u32, dim: usize) -> u32 {
    let mut out = 0u32;
    let mut i = index;
    let mut k = 0usize;
    while i != 0 {
        if i & 1 != 0 {
            out ^= table[dim][k];
        }
        i >>= 1;
        k += 1;
    }
    out
}

/// Burley's hash-based Owen scramble (2020, eq. 2): nested-uniform, bit-reversal based.
pub fn owen_scramble(x: u32, seed: u32) -> u32 {
    let mut x = x.reverse_bits();
    x ^= x.wrapping_mul(0x3d20_adea);
    x = x.wrapping_add(seed);
    x = x.wrapping_mul((seed >> 16) | 1);
    x ^= x.wrapping_mul(0x0552_6c56);
    x ^= x.wrapping_mul(0x53a2_2864);
    x.reverse_bits()
}

/// Flatten the table to `vec4` entries for the GPU uniform (`DIMS * BITS / 4` of them).
pub fn to_vec4(table: &[[u32; BITS]]) -> Vec<[u32; 4]> {
    table
        .iter()
        .flat_map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .map(|c| [c[0], c[1], c[2], c[3]])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn van_der_corput_first_points() {
        let t = direction_numbers();
        let got: Vec<f64> = (0..8)
            .map(|i| sobol_u32(&t, i, 0) as f64 / 4294967296.0)
            .collect();
        assert_eq!(got, vec![0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]);
    }

    #[test]
    fn polynomials_are_primitive_and_distinct() {
        let p = primitive_polynomials(20);
        assert_eq!(p[0], 0b11); // x + 1
        assert_eq!(p[1], 0b111); // x^2 + x + 1
        assert_eq!(p[2], 0b1011); // x^3 + x + 1
        let mut q = p.clone();
        q.sort();
        q.dedup();
        assert_eq!(q.len(), p.len());
    }

    /// (0,2)-net property in dimensions 0 and 1: the first 4^k points place exactly
    /// one point in each cell of a 2^k × 2^k grid.
    #[test]
    fn first_points_form_a_net_in_2d() {
        let t = direction_numbers();
        for k in 1..=4u32 {
            let n = 1u32 << (2 * k);
            let g = 1u32 << k;
            let mut cells = vec![0u32; (g * g) as usize];
            for i in 0..n {
                let x = (sobol_u32(&t, i, 0) >> (32 - k)) as usize;
                let y = (sobol_u32(&t, i, 1) >> (32 - k)) as usize;
                cells[y * g as usize + x] += 1;
            }
            assert!(cells.iter().all(|&c| c == 1), "k={k}: {cells:?}");
        }
    }

    #[test]
    fn owen_scramble_is_a_bijection_on_a_block() {
        // Scrambling must not create collisions: check a block of 4096 values.
        let mut seen: Vec<u32> = (0..4096u32)
            .map(|i| owen_scramble(i << 20, 0xdead_beef) >> 20)
            .collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 4096);
    }
}
