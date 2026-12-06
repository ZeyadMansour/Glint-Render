# Research notes

One write-up per technique (brief §5.6): manifold NEE, path guiding, neural
importance sampling, and the denoiser. Each note covers the method and its
citations, the WebGPU-specific design, the validation against reference, and
equal-time / equal-sample convergence comparisons against the baseline.

## M6 summary

Scene: `glass-water-caustic`. Metric: per-pixel luminance variance over the
floor region under the water sphere (24 seeds per set, three seed sets; software adapter
timings; iPhone figures derived from measured phone cost ratios).

| Technique | Note | Unbiased (vs baseline, 16 × 512 spp) | Equal spp | Equal time |
|---|---|---|---|---|
| Manifold NEE (planar, MIS; cut-off 2) | [manifold-nee.md](manifold-nee.md) | +1.2σ (fresh seeds +0.5σ) | 6.7–7.4× | **3.1–3.8×** software; ≈4.7–5.3× iPhone (derived) |
| Path guiding | [path-guiding.md](path-guiding.md) | −0.4σ | 0.93–1.03× | 0.43–0.56× software; ≈0.47–0.53× iPhone |
| MNEE + guiding | both | +1.3σ | 6.0–7.2× | 2.4–3.2× software; ≈2.5–3.0× iPhone (derived) |

M6's acceptance criterion (measurable equal-time variance reduction on the
glass-and-water caustic scene) is met by manifold NEE. Path guiding is
implemented and unbiased but does not help on this scene; the note records why
and what might change that.
