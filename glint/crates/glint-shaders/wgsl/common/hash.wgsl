// common/hash.wgsl
// Integer hashing for decorrelated randomness.
// Inputs: u32. Outputs: u32 / f32 in [0,1).
// Invariant: bit-exact with `glint_core::hash` (checked by `glint selftest`
// and the GPU harness test).
// Source: Jarzynski & Olano, "Hash Functions for GPU Rendering", JCGT 2020.

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Top 24 bits -> [0,1); exactly representable, so CPU and GPU agree.
fn u32_to_unit_f32(x: u32) -> f32 {
    return f32(x >> 8u) * (1.0 / 16777216.0);
}
