//! # glint-core
//!
//! CPU-side foundation of the Glint path tracer: render settings, the
//! GPU-shared uniform layouts, and (from M1 onward) scene representation,
//! BVH construction and sampling tables.
//!
//! Every struct in [`gpu_types`] is mirrored by a WGSL struct of the same name
//! in `glint-shaders/wgsl`. Their size and alignment are asserted by layout
//! tests in `glint-shaders` (which reflect the WGSL with `naga`), so CPU and GPU
//! can never silently drift apart.

pub mod bsdf;
pub mod bvh;
pub mod envmap;
pub mod gpu_types;
pub mod hash;
pub mod intersect;
pub mod manifold;
pub mod math;
pub mod metrics;
pub mod ms;
pub mod scene;
pub mod settings;
pub mod sobol;
pub mod texture;

pub use gpu_types::{
    CameraUniforms, FrameUniforms, GpuBvhNode, GpuEmitter, GpuMaterial, GpuTriangle, HashParams,
    PathParams,
};
pub use scene::{Camera, GpuScene, Instance, Lens, Material, Scene, SceneObject, Sphere, Triangle};
pub use settings::RenderSettings;
