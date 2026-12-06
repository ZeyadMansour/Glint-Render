// kernels/denoise.wgsl
// M5 non-neural denoiser (fallback): an edge-avoiding à-trous wavelet filter (Dammertz et
// al. 2010; SVGF's filter without the variance estimate, Schied et al. 2017 §4.2).
//   prepare: accumulated mean radiance (sum / samples) -> ping buffer
//   atrous:  one filter step with stride `stride` (1, 2, 4, 8, 16); B3 spline weights
// Edge stopping weights: colour (radiance difference), albedo (texture edges), normal (power
// of the cosine, orientation-agnostic) and depth (relative difference). Reads the accumulation
// buffer only.

struct DenoiseParams {
    width: u32,
    height: u32,
    stride: u32,
    _p0: u32,
    sigma_color: f32,
    sigma_albedo: f32,
    normal_power: f32,
    sigma_depth: f32,
}

@group(0) @binding(0) var<uniform> dp: DenoiseParams;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> albedo: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> guide: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> dst: array<vec4<f32>>;

// 1-D B3 spline (1, 4, 6, 4, 1) / 16, tap k in -2..2.
fn b3(k: i32) -> f32 {
    let a = abs(k);
    if (a == 0) {
        return 0.375;
    }
    if (a == 1) {
        return 0.25;
    }
    return 0.0625;
}

@compute @workgroup_size(8, 8)
fn prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dp.width || gid.y >= dp.height) {
        return;
    }
    let i = gid.y * dp.width + gid.x;
    let a = accum[i];
    dst[i] = vec4<f32>(a.rgb / max(a.a, 1.0), 0.0);
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= dp.width || gid.y >= dp.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let i = gid.y * dp.width + gid.x;
    let cp = src[i].rgb;
    let gp = guide[i];
    let ap = albedo[i].rgb;
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let qx = x + dx * i32(dp.stride);
            let qy = y + dy * i32(dp.stride);
            if (qx < 0 || qy < 0 || qx >= i32(dp.width) || qy >= i32(dp.height)) {
                continue;
            }
            let j = u32(qy) * dp.width + u32(qx);
            let cq = src[j].rgb;
            let gq = guide[j];
            let dc = cp - cq;
            let wc = exp(-dot(dc, dc) / (dp.sigma_color * dp.sigma_color + 1e-10));
            let da = ap - albedo[j].rgb;
            let wa = exp(-dot(da, da) / (dp.sigma_albedo * dp.sigma_albedo + 1e-10));
            let wn = pow(max(abs(dot(gp.xyz, gq.xyz)), 1e-6), dp.normal_power);
            let rel = abs(gp.w - gq.w) / max(min(gp.w, gq.w), 1e-3);
            let wd = exp(-rel / dp.sigma_depth);
            let w = b3(dy) * b3(dx) * wc * wa * wn * wd;
            sum += w * cq;
            wsum += w;
        }
    }
    // The centre tap has weight b3(0)^2 > 0 and all edge terms are 1 there, so wsum > 0.
    dst[i] = vec4<f32>(sum / wsum, 0.0);
}
