// common/guide.wgsl
// Path guiding (M6 stage 3): a learned spatial-directional distribution of incident radiance,
// sampled in a one-sample mixture with the BSDF. Write-up: docs/research/path-guiding.md.
//
// A GPU- and WebGPU-sized take on practical path guiding (Müller et al. 2017). PPG adapts a
// spatial binary tree and per-leaf directional quadtrees; trees are awkward in WGSL (no
// recursion, no dynamic allocation), so both levels are fixed here, sized for a WebGPU
// memory budget:
//   * spatial: a GUIDE_RES³ grid over the scene bounds;
//   * directional: GUIDE_SIDE² equal-area bins over the sphere (z = cos θ about +y, and φ, both
//     uniform), so every bin has solid angle 4π / GUIDE_BINS.
// One storage buffer of u32 words (3 MB at the defaults) holds:
//   [0, 8)        header: scene bounds min (3 f32), max (3 f32), deposit scale (f32), unused;
//   GUIDE_E + ... per cell and bin, accumulated energy (f32 bits; written by guide_build);
//   GUIDE_T + ... per cell, the sampling CDF over bins (f32 bits; read by the path kernel);
//   GUIDE_A + ... per cell and bin, this frame's deposits (fixed-point, atomicAdd).
// Training is online: every path deposits the radiance it found behind each guided vertex
// (divided by the sampling density: an estimate of the bin's incident flux) into GUIDE_A;
// after each frame guide_build folds GUIDE_A into GUIDE_E and rebuilds GUIDE_T. Every frame
// samples a fixed distribution, so every frame is an unbiased estimate and all of them are
// kept in the image: learning costs no discarded samples.
// The guide density mixes in GUIDE_EPS of the uniform density, and the path kernel mixes the
// guide with the BSDF (GUIDE_ALPHA), so the combined density is positive wherever the BSDF is.
//
// Inputs:  @18 guide (read-write); world positions and directions from the path kernel.
// Outputs: guide_sample / guide_pdf for the path kernel; guide_deposit writes this frame's
//          deposits (GUIDE_A); guide_build (one invocation per cell, after the frame) writes
//          GUIDE_E and GUIDE_T.
// Invariants: during a frame GUIDE_E and GUIDE_T are read-only, so the sampled distribution is
//          fixed within the frame; guide_pdf is the exact density of guide_sample.

#ifdef GLINT_GUIDING
@group(0) @binding(18) var<storage, read_write> guide: array<atomic<u32>>;

const GUIDE_RES: u32 = 10u;
const GUIDE_CELLS: u32 = 1000u;
const GUIDE_SIDE: u32 = 16u;
const GUIDE_BINS: u32 = 256u;
const GUIDE_E: u32 = 8u;
const GUIDE_T: u32 = 256008u; // GUIDE_E + GUIDE_CELLS * GUIDE_BINS
const GUIDE_A: u32 = 512008u; // GUIDE_T + GUIDE_CELLS * GUIDE_BINS
const GUIDE_WORDS: u32 = 768008u;
// Largest flux estimate one path vertex deposits (outlier clamp; affects efficiency only).
const GUIDE_CLAMP: f32 = 1000.0;
// Uniform fraction of the guide density.
const GUIDE_EPS: f32 = 0.1;
// BSDF fraction of the continuation mixture.
const GUIDE_ALPHA: f32 = 0.5;
const GUIDE_INV_BIN_SR: f32 = 20.371833; // GUIDE_BINS / (4π)
const GUIDE_TAU: f32 = 6.2831853;

fn guide_f(i: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&guide[i]));
}

fn guide_cell(p: vec3<f32>) -> u32 {
    let lo = vec3<f32>(guide_f(0u), guide_f(1u), guide_f(2u));
    let hi = vec3<f32>(guide_f(3u), guide_f(4u), guide_f(5u));
    let q = clamp((p - lo) / max(hi - lo, vec3<f32>(1e-6)), vec3<f32>(0.0), vec3<f32>(0.99999));
    let c = vec3<u32>(q * f32(GUIDE_RES));
    return c.x + GUIDE_RES * (c.y + GUIDE_RES * c.z);
}

fn guide_bin(d: vec3<f32>) -> u32 {
    let u = clamp((d.y + 1.0) * 0.5, 0.0, 0.99999);
    let v = clamp(atan2(d.z, d.x) / GUIDE_TAU + 0.5, 0.0, 0.99999);
    return u32(u * f32(GUIDE_SIDE)) * GUIDE_SIDE + u32(v * f32(GUIDE_SIDE));
}

// CDF up to and including bin k of a cell.
fn guide_cdf(cell: u32, k: u32) -> f32 {
    return guide_f(GUIDE_T + cell * GUIDE_BINS + k);
}

// Solid-angle density of the guide in world direction d.
fn guide_pdf(cell: u32, d: vec3<f32>) -> f32 {
    let k = guide_bin(d);
    var lo = 0.0;
    if (k > 0u) {
        lo = guide_cdf(cell, k - 1u);
    }
    return max(guide_cdf(cell, k) - lo, 0.0) * GUIDE_INV_BIN_SR;
}

// A world direction from the guide of a cell (bin by CDF inversion, uniform inside the bin).
fn guide_sample(cell: u32, u1: f32, u2: f32, u3: f32) -> vec3<f32> {
    var lo = 0u;
    var hi = GUIDE_BINS - 1u;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (guide_cdf(cell, mid) <= u1) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let iu = lo / GUIDE_SIDE;
    let iv = lo % GUIDE_SIDE;
    let y = -1.0 + 2.0 * (f32(iu) + u2) / f32(GUIDE_SIDE);
    let phi = ((f32(iv) + u3) / f32(GUIDE_SIDE) - 0.5) * GUIDE_TAU;
    let s = sqrt(max(0.0, 1.0 - y * y));
    return vec3<f32>(s * cos(phi), y, s * sin(phi));
}

// Add a flux estimate to a cell's bin (fixed point, stochastic rounding with u in [0, 1)).
fn guide_deposit(cell: u32, bin: u32, value: f32, u: f32) {
    if (!(value > 0.0)) {
        return; // also drops NaN
    }
    let q = u32(floor(min(value, GUIDE_CLAMP) * guide_f(6u) + u));
    if (q > 0u) {
        atomicAdd(&guide[GUIDE_A + cell * GUIDE_BINS + bin], q);
    }
}

// After each frame: fold the deposits into the energy, then rebuild the cell's CDF.
@compute @workgroup_size(64)
fn guide_build(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell = gid.x;
    if (cell >= GUIDE_CELLS) {
        return;
    }
    let inv_scale = 1.0 / guide_f(6u);
    let base = cell * GUIDE_BINS;
    var total = 0.0;
    for (var k = 0u; k < GUIDE_BINS; k++) {
        let add = f32(atomicExchange(&guide[GUIDE_A + base + k], 0u)) * inv_scale;
        let e = guide_f(GUIDE_E + base + k) + add;
        atomicStore(&guide[GUIDE_E + base + k], bitcast<u32>(e));
        total += e;
    }
    var acc = 0.0;
    for (var k = 0u; k < GUIDE_BINS; k++) {
        var pk = 1.0 / f32(GUIDE_BINS);
        if (total > 0.0) {
            pk = (1.0 - GUIDE_EPS) * guide_f(GUIDE_E + base + k) / total + GUIDE_EPS / f32(GUIDE_BINS);
        }
        acc += pk;
        atomicStore(&guide[GUIDE_T + base + k], bitcast<u32>(select(acc, 1.0, k == GUIDE_BINS - 1u)));
    }
}
#endif
