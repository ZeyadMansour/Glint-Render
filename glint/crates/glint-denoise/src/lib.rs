//! # glint-denoise
//!
//! Denoising (milestone M5): an edge-avoiding à-trous wavelet fallback
//! (Dammertz et al. 2010) and a small OIDN-class U-Net run as WGSL compute
//! kernels, with weights shipped in a versioned binary format.
//!
//! Invariant (brief §5.7): denoising reads the accumulation buffer and writes
//! a separate output; it never modifies ground truth.

/// Magic bytes at the start of a Glint denoiser weight file.
pub const WEIGHTS_MAGIC: [u8; 4] = *b"GLDN";
/// Current weight file format version.
pub const WEIGHTS_FORMAT_VERSION: u32 = 1;
