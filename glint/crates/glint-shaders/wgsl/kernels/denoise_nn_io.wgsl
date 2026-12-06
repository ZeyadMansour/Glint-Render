// kernels/denoise_nn_io.wgsl
// M5 neural denoiser: input packing and output residual. Display mapping is Reinhard then gamma
// 1/2.2, the same as tests/scripts/train_denoiser.py.
//   pack:   noisy mean radiance and the first-hit guides, and (for the two-guide network) the
//           through-glass guides -> `channels` input channels per pixel (HWC)
//   finish: display(noisy) + network residual -> RGBA output

struct IoParams {
    width: u32,
    height: u32,
    // Input channels per pixel: 10 (first-hit) or 17 (first-hit + through-glass guides).
    channels: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> io: IoParams;
@group(0) @binding(1) var<storage, read> radiance: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> albedo: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> guide: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> input: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> residual: array<f32>;
@group(0) @binding(7) var<storage, read> glass_albedo: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> glass_guide: array<vec4<f32>>;

fn display(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    return pow(v / (1.0 + v), vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= io.width || gid.y >= io.height) {
        return;
    }
    let i = gid.y * io.width + gid.x;
    let d = guide[i].w;
    let nd = display(radiance[i].rgb);
    let a = albedo[i].rgb;
    let n = guide[i].xyz * 0.5 + 0.5;
    let b = i * io.channels;
    input[b] = nd.x;
    input[b + 1u] = nd.y;
    input[b + 2u] = nd.z;
    input[b + 3u] = a.x;
    input[b + 4u] = a.y;
    input[b + 5u] = a.z;
    input[b + 6u] = n.x;
    input[b + 7u] = n.y;
    input[b + 8u] = n.z;
    input[b + 9u] = d / (1.0 + d);
    if (io.channels == 17u) {
        let ga = glass_albedo[i].rgb;
        let gn = glass_guide[i].xyz * 0.5 + 0.5;
        let gd = glass_guide[i].w;
        input[b + 10u] = ga.x;
        input[b + 11u] = ga.y;
        input[b + 12u] = ga.z;
        input[b + 13u] = gn.x;
        input[b + 14u] = gn.y;
        input[b + 15u] = gn.z;
        input[b + 16u] = gd / (1.0 + gd);
    }
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= io.width || gid.y >= io.height) {
        return;
    }
    let i = gid.y * io.width + gid.x;
    let nd = display(radiance[i].rgb);
    let r = vec3<f32>(residual[i * 3u], residual[i * 3u + 1u], residual[i * 3u + 2u]);
    output[i] = vec4<f32>(nd + r, 1.0);
}
