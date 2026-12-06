// kernels/hash_test.wgsl
// Shader-harness kernel: out[i] = pcg_hash(i ^ seed) for i < count.
// Inputs:  @group(0) @binding(0) uniform HashParams { count, seed, offset }
//          (bound with a dynamic offset: one slot per bounded dispatch chunk)
// Outputs: @group(0) @binding(1) storage array<u32>, length >= count.
// Invariant: compared bit-for-bit against `glint_core::hash::pcg_hash`.
// This is the M0 "same compute shader on native and in the browser" probe.

#include "common/hash.wgsl"

struct HashParams {
    count: u32,
    seed: u32,
    offset: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: HashParams;
@group(0) @binding(1) var<storage, read_write> out_values: array<u32>;

@compute @workgroup_size(LINEAR_WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + params.offset;
    if (i >= params.count) {
        return;
    }
    out_values[i] = pcg_hash(i ^ params.seed);
}
