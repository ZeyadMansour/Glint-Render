//! Render settings: the single home for every tunable (see brief §10,
//! "no magic numbers").

/// Default image width in pixels.
pub const DEFAULT_WIDTH_PX: u32 = 640;
/// Default image height in pixels.
pub const DEFAULT_HEIGHT_PX: u32 = 360;
/// Default RNG seed. Determinism: same seed + scene + settings => same image.
pub const DEFAULT_SEED: u32 = 0x6C69_6E74; // "lint"
/// Compute workgroup edge length for 2D image kernels (8x8 = 64 invocations,
/// within WebGPU's guaranteed `maxComputeInvocationsPerWorkgroup` of 256).
pub const IMAGE_WORKGROUP_SIZE: u32 = 8;
/// Compute workgroup size for 1D kernels (guaranteed-safe on every adapter).
pub const LINEAR_WORKGROUP_SIZE: u32 = 64;
/// Every material texture is resampled to this square edge (pixels) so that all
/// layers of a texture array share one size. Brief §5.4b.
pub const TEXTURE_SIZE_PX: u32 = 1024;
/// Default maximum scattering events per path. 32 bounces of any albedo
/// below 1 leave a truncation bias far below Monte Carlo noise.
pub const DEFAULT_MAX_BOUNCES: u32 = 32;
/// Russian roulette starts at this bounce index (unbiased termination, brief §5.5).
pub const DEFAULT_RR_START_BOUNCE: u32 = 3;
/// Default tile edge in pixels for tiled dispatch (watchdog safety, brief §6).
pub const DEFAULT_TILE_SIZE_PX: u32 = 128;
/// Ray origins are offset along the surface normal by this distance (scene units).
pub const RAY_EPSILON: f32 = 1e-4;
/// Minimum accepted hit distance (scene units).
pub const T_MIN: f32 = 1e-5;
/// Upper bound on workgroups per dispatch dimension. WebGPU guarantees 65535;
/// we stay well under it so a single dispatch can never become a watchdog
/// (TDR) hazard. Larger work is split into multiple dispatches.
pub const MAX_WORKGROUPS_PER_DISPATCH: u32 = 16_384;

/// Top-level render settings owned by the application.
///
/// From M1 this grows to include bounce limits, caustic mode, tone mapping,
/// colour space, spectral/RGB toggle, etc. Everything the GPU needs from it is
/// packed into [`crate::FrameUniforms`] each frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderSettings {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Explicit RNG seed (determinism contract).
    pub seed: u32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: DEFAULT_WIDTH_PX,
            height: DEFAULT_HEIGHT_PX,
            seed: DEFAULT_SEED,
        }
    }
}

impl RenderSettings {
    /// Number of pixels in the output image.
    pub fn pixel_count(&self) -> u32 {
        self.width * self.height
    }

    /// Workgroup counts needed to cover the image with
    /// [`IMAGE_WORKGROUP_SIZE`]-square workgroups.
    pub fn image_workgroups(&self) -> (u32, u32) {
        (
            self.width.div_ceil(IMAGE_WORKGROUP_SIZE),
            self.height.div_ceil(IMAGE_WORKGROUP_SIZE),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workgroups_cover_image() {
        let s = RenderSettings {
            width: 641,
            height: 1,
            seed: 0,
        };
        let (x, y) = s.image_workgroups();
        assert!(x * IMAGE_WORKGROUP_SIZE >= 641);
        assert_eq!(y, 1);
    }
}
