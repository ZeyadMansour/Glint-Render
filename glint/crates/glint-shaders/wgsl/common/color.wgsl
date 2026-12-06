// common/color.wgsl
// Colour helpers. Inputs: linear Rec.709 radiance. Outputs: display-encoded.
// M3 replaces this with the full spectral -> XYZ -> working space pipeline.

// IEC 61966-2-1 sRGB OETF (piecewise), per channel.
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}
