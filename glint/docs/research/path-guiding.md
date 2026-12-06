# Path guiding (M6, stage 3)

Status: implemented, behind a toggle, and unbiased. On the `glass-water-caustic` scene it does
**not** reduce variance: 0.93× at equal samples and 0.43× at equal time (higher variance than the
baseline). Combined with manifold NEE it lowers MNEE's equal-time gain from 3.1–3.8× to 2.4–3.2×.
Toggle: `PathTracerOptions::guiding` (megakernel; off by default; not in spectral mode).
Shader: `common/guide.wgsl` and the guiding branches of `kernels/pathtrace.wgsl`. Measurements:
`glint-gpu/tests/caustic.rs`.

## Method

A WebGPU-sized take on practical path guiding (Müller et al. 2017). PPG learns incident radiance
in an adaptive spatial binary tree with a directional quadtree in each leaf. Trees are awkward in
WGSL (no recursion, no dynamic allocation), so both levels are fixed here:

- **Spatial.** A 10³ grid over the scene bounds.
- **Directional.** 16 × 16 equal-area bins over the sphere (cos θ about +y and φ, both uniform),
  so every bin covers 4π/256 sr.
- **Storage.** One storage buffer of u32 words, 3 MB at the defaults (binding 18): a header with
  the scene bounds and a fixed-point deposit scale, then per cell and bin the accumulated energy,
  the sampling CDF, and this frame's deposits.
- **Training (online).** Each path remembers up to 4 guided vertices. At the end of the path, each
  one deposits the luminance of the radiance found behind it, divided by its sampling density (an
  estimate of the bin's incident flux), into the deposit area with a fixed-point `atomicAdd`
  (stochastic rounding, clamped at 1000). After each frame a `guide_build` kernel folds the
  deposits into the energy and rebuilds each cell's CDF.
- **Sampling.** A one-sample mixture: with probability GUIDE_ALPHA = 0.5 the BSDF is sampled,
  otherwise the guide (bin by CDF inversion, uniform within the bin). The guide density mixes in
  GUIDE_EPS = 0.1 of the uniform density. Either way the path uses the mixture density, and the
  same density (`cont_pdf`) goes into every MIS weight: area NEE, environment NEE, and MNEE.
- **Unbiasedness.** Every frame samples a fixed distribution (the one built from earlier frames),
  so every frame is an unbiased estimate, and all frames are kept: learning discards no samples.
  The combined density is positive wherever the BSDF's is.
- **Limits.** It needs one more storage buffer than the baseline (9) and is disabled on adapters
  that allow fewer.

## Validation

| Check | Result |
|---|---|
| Unbiasedness, ROI mean, 16 × 512 spp chunks | baseline 0.54666 ± 0.00086; guiding 0.54587 ± 0.00187 (difference −0.4σ) |
| Unbiasedness, guiding + MNEE (MNEE cut-off 2) | 0.54811 ± 0.00072 (difference +1.3σ) |

## Equal-sample and equal-time comparison

The setup is the same as in `manifold-nee.md`: 24 seeds, floor region under the water sphere, the
software adapter.

| Config | spp | Variance | Time (s) | var · t | Variance reduction |
|---|---|---|---|---|---|
| Baseline | 32 | 0.680 | 0.094 | 0.0640 | 1.00× |
| Guiding, equal spp | 32 | 0.734 | 0.163 | 0.1199 | 0.93× |
| Guiding, equal time | 18 | 1.596 | 0.093 | 0.1487 | 0.43× |
| MNEE, equal time (for reference) | 14 | 0.209 | 0.089 | 0.0187 | 3.25× |
| MNEE + guiding, equal time | 12 | 0.278 | 0.101 | 0.0282 | 2.44× |

Seeds 0–23, MNEE cut-off 2. On seed sets 1000 and 2000 guiding gives 1.03× and 0.99× at equal spp
and 0.56× at equal time; MNEE + guiding gives 3.22× and 2.48× at equal time.

On an iPhone GPU (full frame, see `manifold-nee.md`) guiding costs 1.96× per sample, which gives
about 0.47× at equal time (derived from the equal-spp variance above).

**Result: negative on this scene.** Guiding costs about 1.7× per sample (training records,
deposits, and the per-frame build) and does not lower per-sample variance, so it loses at equal
time.

## Why it does not help here

These are explanations consistent with the numbers, not separately measured:

- **The target is tiny and seen through a lens.** The caustic radiance at a floor point arrives
  from the small solid angle where the 0.3 × 0.3 light is visible through the sphere. One 4π/256 sr
  bin is much wider than that lobe, so a guided sample lands in the right bin but rarely on the
  light, while the 50% of samples taken from the guide are lost to the cosine lobe elsewhere.
- **Learning time.** At 32 spp the guide has 32 frames to learn from, and the first frames sample
  a nearly uniform distribution. PPG reaches its gains with many more training passes and with
  adaptive, much finer directional resolution where radiance concentrates.
- **Overlap with MNEE.** Where MNEE runs, it already samples the caustic connection directly, so a
  guide that learns "towards the sphere" duplicates it at extra cost.

## What could change the result (untested)

- Adaptive directional resolution (a quadtree per cell, as in PPG) so the caustic lobe gets its own
  small bins.
- A learned or variance-aware BSDF/guide mixture weight instead of a fixed 0.5 (Müller et al. 2019,
  Rath et al. 2020).
- A training phase whose early frames are discarded or down-weighted, which trades unbiased
  learning for a better guide at the target sample count.
- Scenes dominated by indirect diffuse transport (light entering a room through a gap), where
  guiding usually helps most. This caustic scene is the M6 test case, not that kind of scene.

## References

- Müller, T., Gross, M. & Novák, J. 2017. Practical Path Guiding for Efficient Light-Transport
  Simulation. Computer Graphics Forum 36(4).
- Müller, T. 2019. "Practical Path Guiding" in Production. SIGGRAPH 2019 course notes (Path Guiding
  in Production).
- Rath, A., Grittmann, P., Herholz, S., Vévoda, P., Slusallek, P. & Křivánek, J. 2020.
  Variance-Aware Path Guiding. ACM TOG 39(4).
- Veach, E. & Guibas, L. 1995. Optimally Combining Sampling Techniques for Monte Carlo Rendering
  (one-sample MIS).
