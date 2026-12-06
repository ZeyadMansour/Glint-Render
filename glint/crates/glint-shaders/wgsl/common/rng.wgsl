// common/rng.wgsl
// Per-sample random numbers, one dimension per call.
//
// Two modes, selected per dispatch (PathParams flag FLAG_SOBOL):
//  * Sobol with Owen scrambling (default): dimension d of sample `frame` is
//    owen_scramble(sobol(frame, d), seed(pixel, d)). The direction table
//    `sobol_dirs` is glint_core::sobol::direction_numbers(), uploaded as a uniform.
//    Dimensions >= SOBOL_DIMS fall back to hashing.
//  * Hash: every dimension is an independent PCG-hash draw.
// Both are deterministic in (seed, pixel, frame, dimension), so tiling and the
// wavefront split cannot change the image.
// Sources: Burley 2020 (hash-based Owen scrambling); Sobol 1967; PCG (O'Neill 2014).

#include "common/hash.wgsl"

const SOBOL_DIMS: u32 = 256u;

// Direction numbers, 32 per dimension, packed four per vec4 (glint_core::sobol).
@group(0) @binding(15) var<uniform> sobol_dirs: array<vec4<u32>, 2048>;

struct RngState {
    pixel: u32,
    frame: u32,
    seed: u32,
    dim: u32,
    sobol: u32,
}

fn rng_init(pixel: u32, frame: u32, seed: u32, use_sobol: bool) -> RngState {
    var s: RngState;
    s.pixel = pixel;
    s.frame = frame;
    s.seed = seed;
    s.dim = 0u;
    s.sobol = select(0u, 1u, use_sobol);
    return s;
}

fn sobol_dir(dim: u32, bit: u32) -> u32 {
    let i = dim * 32u + bit;
    return sobol_dirs[i >> 2u][i & 3u];
}

// Sobol point `index` in dimension `dim`, as a u32 fraction of 2^32.
fn sobol_u32(index: u32, dim: u32) -> u32 {
    var out = 0u;
    for (var k = 0u; k < 32u; k++) {
        if (((index >> k) & 1u) != 0u) {
            out = out ^ sobol_dir(dim, k);
        }
    }
    return out;
}

// Burley 2020, hash-based Owen scrambling (matches glint_core::sobol::owen_scramble).
fn owen_scramble(x_in: u32, seed: u32) -> u32 {
    var x = reverseBits(x_in);
    x = x ^ (x * 0x3d20adeau);
    x = x + seed;
    x = x * ((seed >> 16u) | 1u);
    x = x ^ (x * 0x05526c56u);
    x = x ^ (x * 0x53a22864u);
    return reverseBits(x);
}

// Next value in [0, 1) for the current dimension; advances the dimension counter.
fn rng_next(state: ptr<function, RngState>) -> f32 {
    let d = (*state).dim;
    (*state).dim = d + 1u;
    let dim_seed = pcg_hash((*state).seed ^ (d * 0x9e3779b9u));
    if ((*state).sobol != 0u && d < SOBOL_DIMS) {
        let pix_seed = pcg_hash((*state).pixel ^ dim_seed);
        return u32_to_unit_f32(owen_scramble(sobol_u32((*state).frame, d), pix_seed));
    }
    return u32_to_unit_f32(pcg_hash((*state).pixel ^ pcg_hash((*state).frame + pcg_hash(dim_seed))));
}
