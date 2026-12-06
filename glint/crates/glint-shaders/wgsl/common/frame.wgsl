// common/frame.wgsl
// Per-frame uniforms shared by every kernel.
// Invariant: layout must match `glint_core::FrameUniforms` (asserted by the
// `layout` tests in glint-shaders). Field order and types are load-bearing.

struct FrameUniforms {
    width: u32,
    height: u32,
    frame_index: u32,
    seed: u32,
}
