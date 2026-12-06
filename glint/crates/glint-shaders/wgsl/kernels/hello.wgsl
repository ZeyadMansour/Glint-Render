// kernels/hello.wgsl
// M0 "hello triangle", rasterised in a compute shader (Glint renders entirely
// in compute; there is no hardware RT in WebGPU). Writes one progressive
// sample per pixel into the f32 accumulation buffer, exactly as the path
// tracer will from M1: accum[p] += sample, w = sample count.
//
// Inputs:  @binding(0) FrameUniforms
// Outputs: @binding(1) accum: array<vec4<f32>>, length = width*height
//          (rgb = running sum of linear radiance, a = sample count)
// Invariant: each invocation touches only its own pixel (no races).

#include "common/frame.wgsl"
#include "common/hash.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read_write> accum: array<vec4<f32>>;

fn edge(a: vec2<f32>, b: vec2<f32>, p: vec2<f32>) -> f32 {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

@compute @workgroup_size(IMAGE_WORKGROUP_SIZE, IMAGE_WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= frame.width || gid.y >= frame.height) {
        return;
    }
    let pixel = gid.y * frame.width + gid.x;

    // Jittered sub-pixel position => progressive anti-aliasing.
    let h0 = pcg_hash(pixel ^ pcg_hash(frame.frame_index ^ frame.seed));
    let h1 = pcg_hash(h0);
    let jitter = vec2<f32>(u32_to_unit_f32(h0), u32_to_unit_f32(h1));
    let res = vec2<f32>(f32(frame.width), f32(frame.height));
    // NDC-ish coords, y up, aspect-corrected.
    var p = (vec2<f32>(gid.xy) + jitter) / res * 2.0 - 1.0;
    p.y = -p.y;
    p.x *= res.x / res.y;

    let a = vec2<f32>(0.0, 0.8);
    let b = vec2<f32>(-0.75, -0.65);
    let c = vec2<f32>(0.75, -0.65);
    let area = edge(a, b, c);
    let w0 = edge(b, c, p) / area;
    let w1 = edge(c, a, p) / area;
    let w2 = edge(a, b, p) / area;

    // Background: dim vertical gradient (linear radiance).
    var color = mix(vec3<f32>(0.02, 0.02, 0.03), vec3<f32>(0.10, 0.12, 0.16), p.y * 0.5 + 0.5);
    if (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) {
        color = w0 * vec3<f32>(1.0, 0.25, 0.1) + w1 * vec3<f32>(0.1, 1.0, 0.35) + w2 * vec3<f32>(0.15, 0.3, 1.0);
    }

    var acc = accum[pixel];
    if (frame.frame_index == 0u) {
        acc = vec4<f32>(0.0);
    }
    accum[pixel] = acc + vec4<f32>(color, 1.0);
}
