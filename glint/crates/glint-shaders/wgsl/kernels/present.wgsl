// kernels/present.wgsl
// Resolve + present: fullscreen triangle that reads the accumulation buffer,
// divides by the sample count, applies an optional tone map and encodes for display.
// Inputs:  @binding(0) FrameUniforms, @binding(1) accum (read-only),
//          @binding(2) PresentParams (exposure scale; aces = 1 for the ACES filmic curve
//          (Narkowicz 2015), else clamp). Runtime values, so display changes need no recompile.
// Outputs: colour attachment. Defines:
//   OUTPUT_LINEAR_TO_SRGB  apply the sRGB OETF (UNORM targets; *-srgb targets encode in hardware)
// Invariant: never writes the accumulation buffer (ground truth stays clean).

#include "common/frame.wgsl"
#include "common/color.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;

struct PresentParams {
    exposure: f32,
    aces: u32,
    _p0: u32,
    _p1: u32,
}
@group(0) @binding(2) var<uniform> display: PresentParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Single oversized triangle covering the viewport.
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var out: VsOut;
    out.pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(uv.x, 1.0 - uv.y);
    return out;
}

// ACES filmic approximation (Narkowicz, 2015); input linear, output roughly [0, 1].
fn aces_fit(x: f32) -> f32 {
    let v = max(x, 0.0);
    return (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let px = min(vec2<u32>(in.uv * vec2<f32>(f32(frame.width), f32(frame.height))),
                 vec2<u32>(frame.width - 1u, frame.height - 1u));
    let acc = accum[px.y * frame.width + px.x];
    var rgb = max(acc.rgb / max(acc.a, 1.0), vec3<f32>(0.0)) * display.exposure;
    if (display.aces == 1u) {
        rgb = vec3<f32>(aces_fit(rgb.r), aces_fit(rgb.g), aces_fit(rgb.b));
    }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
#ifdef OUTPUT_LINEAR_TO_SRGB
    rgb = linear_to_srgb(rgb);
#endif
    return vec4<f32>(rgb, 1.0);
}
