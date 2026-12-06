//! `#[repr(C)]` structs uploaded to the GPU. Each one has a WGSL twin with the
//! same name and field order; `glint-shaders` tests assert matching layouts.

use bytemuck::{Pod, Zeroable};

use crate::settings::RenderSettings;

/// Per-frame uniforms. WGSL twin: `FrameUniforms` in `wgsl/common/frame.wgsl`.
///
/// Layout: 4 × u32 = 16 bytes, 16-byte aligned (uniform buffer rules).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct FrameUniforms {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Progressive frame index (accumulated sample count before this frame).
    pub frame_index: u32,
    /// Explicit RNG seed.
    pub seed: u32,
}

impl FrameUniforms {
    /// Build uniforms for `frame_index` from the application settings.
    pub fn new(settings: &RenderSettings, frame_index: u32) -> Self {
        Self {
            width: settings.width,
            height: settings.height,
            frame_index,
            seed: settings.seed,
        }
    }
}

/// Parameters of the `kernels/hash_test.wgsl` self-test kernel. WGSL twin:
/// `HashParams`. 16 bytes; bound with a dynamic offset (one slot per chunk).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct HashParams {
    /// Total number of values to produce.
    pub count: u32,
    /// Seed XORed into each index before hashing.
    pub seed: u32,
    /// Index of the first element covered by this dispatch chunk.
    pub offset: u32,
    /// Padding to 16 bytes.
    pub _pad: u32,
}

/// Camera uniforms. WGSL twin: `CameraUniforms`. 64 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CameraUniforms {
    /// Eye position.
    pub origin: [f32; 3],
    /// `tan(vfov / 2)`.
    pub tan_half_fov: f32,
    /// Unit vector to the right of the image.
    pub right: [f32; 3],
    /// Image aspect ratio (width / height).
    pub aspect: f32,
    /// Unit vector to the top of the image.
    pub up: [f32; 3],
    /// Thin-lens aperture radius (0: pinhole). WGSL twin: `lens_radius`.
    pub lens_radius: f32,
    /// Unit viewing direction.
    pub forward: [f32; 3],
    /// Distance to the focal plane along the view direction. WGSL twin: `focus_dist`.
    pub focus_dist: f32,
}

/// Path tracer parameters for one tile dispatch. WGSL twin: `PathParams`.
/// 80 bytes; bound with a dynamic offset (one slot per tile).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PathParams {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Index of the sample being added (0 clears the accumulation buffer).
    pub frame_index: u32,
    /// Explicit RNG seed.
    pub seed: u32,
    /// Tile origin x (pixels).
    pub tile_x: u32,
    /// Tile origin y (pixels).
    pub tile_y: u32,
    /// Tile width (pixels).
    pub tile_w: u32,
    /// Tile height (pixels).
    pub tile_h: u32,
    /// Maximum number of scattering events per path.
    pub max_bounces: u32,
    /// Bounce index from which Russian roulette starts.
    pub rr_start_bounce: u32,
    /// Number of spheres.
    pub sphere_count: u32,
    /// Number of triangles.
    pub tri_count: u32,
    /// Constant environment radiance.
    pub env: [f32; 3],
    /// Bit flags, see [`PathParams::FLAG_USE_BVH`] and [`PathParams::FLAG_NEE`].
    pub flags: u32,
    /// Number of emissive triangles in the emitter list.
    pub emitter_count: u32,
    /// Total area of all emissive triangles (scene units squared).
    pub light_area: f32,
    /// Probability of choosing the environment map for light sampling (0 without a map).
    pub env_prob: f32,
    /// Padding.
    pub _p1: u32,
}

impl PathParams {
    /// Traverse the BVH (otherwise brute-force over all triangles).
    pub const FLAG_USE_BVH: u32 = 1;
    /// Next-event estimation with area lights, combined with BSDF sampling by MIS.
    pub const FLAG_NEE: u32 = 2;
    /// Owen-scrambled Sobol sampling (otherwise per-dimension hash randomness).
    pub const FLAG_SOBOL: u32 = 4;
    /// An environment map is bound (replaces the constant environment).
    pub const FLAG_ENVMAP: u32 = 8;
    /// Spectral transport: hero wavelengths, dispersion, XYZ output (megakernel, grey scenes).
    pub const FLAG_SPECTRAL: u32 = 16;
    /// Manifold next-event estimation through smooth glass spheres (M6), MIS-combined with BSDF
    /// sampling (megakernel only).
    pub const FLAG_MNEE: u32 = 32;
}

/// One node of the flattened BVH. WGSL twin: `GpuBvhNode`. 32 bytes.
///
/// Interior (`count == 0`): children are nodes `left_first` and
/// `left_first + 1`. Leaf (`count > 0`): triangles
/// `left_first .. left_first + count` of the (reordered) triangle buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuBvhNode {
    /// Bounds minimum.
    pub bmin: [f32; 3],
    /// First child (interior) or first triangle (leaf).
    pub left_first: u32,
    /// Bounds maximum.
    pub bmax: [f32; 3],
    /// Triangle count (0 for interior nodes).
    pub count: u32,
}

/// Triangle in vertex + edge form. WGSL twin: `GpuTriangle`. 48 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuTriangle {
    /// First vertex.
    pub v0: [f32; 3],
    /// Material index.
    pub material: u32,
    /// `v1 - v0`.
    pub e1: [f32; 3],
    /// Padding.
    pub _p0: u32,
    /// `v2 - v0`.
    pub e2: [f32; 3],
    /// Padding.
    pub _p1: u32,
}

impl From<&crate::scene::Triangle> for GpuTriangle {
    fn from(t: &crate::scene::Triangle) -> Self {
        Self {
            v0: t.v[0],
            material: t.material,
            e1: crate::math::sub(t.v[1], t.v[0]),
            _p0: 0,
            e2: crate::math::sub(t.v[2], t.v[0]),
            _p1: 0,
        }
    }
}

/// Principled material. WGSL twin: `GpuMaterial`. 48 bytes.
///
/// Offsets: albedo 0, metallic 12, emission 16, roughness 28, specular 32.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuMaterial {
    /// Base colour (diffuse albedo for dielectrics, F0 for metals).
    pub albedo: [f32; 3],
    /// 0 = dielectric, 1 = conductor.
    pub metallic: f32,
    /// Emitted radiance.
    pub emission: [f32; 3],
    /// GGX roughness in `[0, 1]`; alpha = roughness².
    pub roughness: f32,
    /// Dielectric specular strength (Disney); 0.5 ⇒ F0 = 0.04.
    pub specular: f32,
    /// Base-colour texture layer, or -1 for none (sRGB array).
    pub base_tex: i32,
    /// Metallic-roughness texture layer, or -1 for none (linear array; G = roughness, B = metallic).
    pub mr_tex: i32,
    /// Tangent-space normal-map layer, or -1 for none (linear array).
    pub normal_tex: i32,
    /// Emissive-texture layer, or -1 for none (sRGB array; multiplies `emission`).
    pub emissive_tex: i32,
    /// Padding.
    /// Index of refraction for transmission.
    pub ior: f32,
    /// 1 = smooth glass (transmission), 0 = opaque.
    pub transmission: f32,
    /// Cauchy B coefficient in µm² (0 = no dispersion).
    pub cauchy_b: f32,
}

/// Per-vertex attributes of a triangle corner, 3 per triangle in triangle order.
/// WGSL twin: `VertexAttr`. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VertexAttr {
    /// Shading normal (unit length; flat normal for flat-shaded triangles).
    pub n: [f32; 3],
    /// Texture coordinate u.
    pub u: f32,
    /// Texture coordinate v.
    pub v: [f32; 2],
    /// Padding.
    pub _p: [f32; 2],
    /// Tangent (xyz) and handedness (w); w = 0 means no tangent was supplied.
    pub tan: [f32; 4],
}

/// Entry of the emissive-triangle list used for next-event estimation.
/// WGSL twin: `GpuEmitter`. 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuEmitter {
    /// Index into the triangle buffer.
    pub tri: u32,
    /// Triangle area.
    pub area: f32,
    /// Cumulative area up to and including this emitter (for area-proportional selection).
    pub cdf: f32,
    /// Padding.
    pub _p0: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_uniforms_size() {
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 16);
        assert_eq!(std::mem::align_of::<FrameUniforms>(), 4);
        assert_eq!(std::mem::size_of::<CameraUniforms>(), 64);
        assert_eq!(std::mem::size_of::<PathParams>(), 80);
        assert_eq!(std::mem::size_of::<GpuBvhNode>(), 32);
        assert_eq!(std::mem::size_of::<GpuTriangle>(), 48);
        assert_eq!(std::mem::size_of::<GpuMaterial>(), 64);
        assert_eq!(std::mem::size_of::<VertexAttr>(), 48);
        assert_eq!(std::mem::size_of::<GpuEmitter>(), 16);
    }
}
