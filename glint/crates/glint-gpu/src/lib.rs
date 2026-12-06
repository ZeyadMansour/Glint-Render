//! # glint-gpu
//!
//! Device management and GPU execution for Glint, identical on native
//! (Vulkan/Metal/DX12 via `wgpu`) and in the browser (WebGPU).
//!
//! * [`GpuContext`] — adapter/device creation, capability detection
//!   ([`Capabilities`]), device-loss and uncaptured-error tracking.
//! * [`kernel`] — shader compilation through the `glint-shaders`
//!   preprocessor with scoped, line-mapped error reporting.
//! * [`readback`] — async buffer readback that works on both targets.
//! * [`selftest`] — the M0 hash kernel compared bit-for-bit with the CPU.
//! * [`hello`] — the M0 compute-rasterised triangle + present pass, the
//!   skeleton of the accumulate → resolve → present pipeline.

pub mod caps;
pub mod context;
pub mod denoise;
pub mod error;
pub mod hello;
pub mod kernel;
pub mod neural;
pub mod pathtracer;
pub mod readback;
pub mod selftest;
pub mod timing;
pub mod wavefront;

pub use caps::Capabilities;
pub use context::{ContextOptions, GpuContext};
pub use error::GpuError;
pub use pathtracer::{DisplaySettings, PathTracer, PathTracerOptions};
pub use wgpu;
