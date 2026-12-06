//! Error type for all GPU-side failures, with messages meant for end users.

/// GPU failure.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No WebGPU-capable adapter (browser without WebGPU, or no driver).
    #[error("no compatible GPU adapter found: {0}")]
    NoAdapter(String),
    /// `requestDevice` failed (limits/features unavailable).
    #[error("failed to create GPU device: {0}")]
    DeviceRequest(String),
    /// The device was lost (driver reset/TDR, tab backgrounded, `destroy()`).
    /// Recover by creating a new [`crate::GpuContext`].
    #[error("GPU device lost: {0}")]
    DeviceLost(String),
    /// Shader preprocessing or compilation failed.
    #[error("shader error: {0}")]
    Shader(String),
    /// A validation error was raised by WebGPU.
    #[error("GPU validation error: {0}")]
    Validation(String),
    /// Out of GPU memory.
    #[error("GPU out of memory: {0}")]
    OutOfMemory(String),
    /// Buffer mapping failed.
    #[error("buffer readback failed: {0}")]
    Readback(String),
    /// Surface (canvas/window) failure.
    #[error("surface error: {0}")]
    Surface(String),
}

impl From<glint_shaders::ShaderError> for GpuError {
    fn from(e: glint_shaders::ShaderError) -> Self {
        Self::Shader(e.to_string())
    }
}

impl From<wgpu::Error> for GpuError {
    fn from(e: wgpu::Error) -> Self {
        match e {
            wgpu::Error::OutOfMemory { .. } => Self::OutOfMemory(e.to_string()),
            _ => Self::Validation(e.to_string()),
        }
    }
}
