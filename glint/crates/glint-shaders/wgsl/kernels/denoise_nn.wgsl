// kernels/denoise_nn.wgsl
// M5 neural denoiser: one 3x3 convolution layer with zero padding, dilation `dil`, optional ReLU.
// Activations are HWC f32 arrays: index (y*W + x)*C + c. Weights follow the layout written by
// tests/scripts/train_denoiser.py: w[((co*cin + ci)*3 + ky)*3 + kx] at `w_off`, biases at `b_off`.
// One invocation computes all output channels of one pixel.

struct ConvParams {
    cin: u32,
    cout: u32,
    dil: u32,
    relu: u32,
    w_off: u32,
    b_off: u32,
    width: u32,
    height: u32,
}

@group(0) @binding(0) var<uniform> cp: ConvParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> act_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> act_out: array<f32>;

@compute @workgroup_size(8, 8)
fn conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cp.width || gid.y >= cp.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let dil = i32(cp.dil);
    let w = i32(cp.width);
    let h = i32(cp.height);
    let pix = gid.y * cp.width + gid.x;
    for (var co = 0u; co < cp.cout; co++) {
        var acc = weights[cp.b_off + co];
        for (var ky = 0; ky < 3; ky++) {
            for (var kx = 0; kx < 3; kx++) {
                let yy = y + (ky - 1) * dil;
                let xx = x + (kx - 1) * dil;
                if (yy < 0 || xx < 0 || yy >= h || xx >= w) {
                    continue;
                }
                let base = (u32(yy) * cp.width + u32(xx)) * cp.cin;
                let k = u32(ky * 3 + kx);
                for (var ci = 0u; ci < cp.cin; ci++) {
                    acc += weights[cp.w_off + (co * cp.cin + ci) * 9u + k] * act_in[base + ci];
                }
            }
        }
        if (cp.relu != 0u) {
            acc = max(acc, 0.0);
        }
        act_out[pix * cp.cout + co] = acc;
    }
}
