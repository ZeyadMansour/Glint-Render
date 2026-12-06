# Manifold next-event estimation for glass-sphere caustics (M6)

Status: **done.** On the `glass-water-caustic` scene the GPU estimator (planar manifold NEE,
MIS-combined with BSDF sampling) is unbiased against the baseline. Inside the floor region under
the water sphere it cuts per-pixel variance **3.1–3.8× at equal time** on the software adapter
(an estimated 4.7–5.3× on an iPhone GPU, derived; see below) and 6.7–7.4× at equal samples, with
the ownership cut-off MNEE_JAC_MAX = 2 (raised from 1 after the cut-off sweep below).
Toggle: `PathTracerOptions::mnee` (megakernel; off by default). Shader: `common/mnee.wgsl` and the
MNEE block in `kernels/pathtrace.wgsl`. Measurements: `glint-gpu/tests/caustic.rs`.

The route there had two stages. Stage 1 (general specular manifold sampling with Newton walks, on
the CPU) was unbiased but never beat the baseline at equal time; it is kept below as a record.
Stage 2 dropped the general walk for a solver that exploits the sphere's symmetry. That made the
per-sample cost small enough to win, and it runs on the GPU.

## Stage 2: planar MNEE on the GPU

### Method

The path segment of interest is x1 (a diffuse vertex) → x2 (sphere entry) → x3 (sphere exit) → y
(a point on the area light). Manifold NEE (Hanika et al. 2015) samples y on the light, then finds
the specular chains that connect x1 to y.

- **Symmetry reduction.** For a single sphere, the incident ray, both normals and every refracted
  ray lie in one plane, the plane through x1, the sphere centre c and the light point y. So every
  chain x1 → sphere → y lies in that plane, and finding chains is a 1D root problem over φ, the
  in-plane angle of the start direction ω1. φ ranges over the directions from x1 that hit the
  sphere: |φ| < asin(r / |c − x1|). This replaces the 2D Newton walk of stage 1 with a
  deterministic 1D search that finds every root.
- **Residual.** g(φ) is the signed sine of the angle between the exit direction d3 and the
  direction from x3 to y, measured about the plane normal. Beyond 90° it is extended continuously
  and monotonically as ±(2 − |sin|), so no atan2 is needed and |g| < 1 holds exactly when the ray
  points within 90° of y. Chains are the zeros of g.
- **Bracketing.** g is sampled at 25 angles (MNEE_SAMPLES = 24 cells). A cell whose ends differ
  in sign is refined with Illinois (modified regula falsi). A cell whose ends share a sign but sit
  at a local extremum of g heading towards zero may hide a merging pair of roots (a caustic fold).
  A golden-section search for that extremum stops as soon as g changes sign; the split point then
  brackets both roots, and each is refined. A slope gate skips extrema too far from zero to reach
  it.
- **Silhouette recovery.** The two end samples graze the sphere. In f32 the ray-sphere
  discriminant there can cancel to zero although the chain exists, so an invalid end sample is
  bisected inward (MNEE_EDGE_ITERS = 12) to the outermost valid angle. Without this the outermost
  cells were skipped, and the fold root nearest the silhouette was lost.
- **Density.** The chain's light-sampling density in solid angle at x1 is
  p_m = (1/A_light) / J, with J = dω1/dA_y. J is computed exactly with forward-mode ray
  differentials, propagating two tangent perturbations of ω1 through both refractions to the light
  plane. The contribution is f · cos θ1 · T · L_e / p_m, where T = (1 − R2)(1 − R3) is the Fresnel
  transmittance. T is also the probability that glass sampling picks both refraction branches, so
  the BSDF-side density of the same chain is p_b = p_bsdf(ω1) · T.
- **Visibility.** Three rays per chain: x1 → x2 and x2 → x3 must hit this sphere at the predicted
  distance, and x3 → y must be clear.
- **Where it runs.** At the first non-glass vertex of each path (the visible surface, or the
  surface seen through glass), when at least three bounces of budget remain. Deeper vertices keep
  BSDF-only caustics at full weight, so this does not bias the estimator. Not in spectral mode.

### MIS partition

MNEE and BSDF sampling both generate x1 → sphere → light chains, so they are combined with the
power heuristic. The BSDF side tracks chains with a small state machine (left a diffuse vertex at
which MNEE ran → entered sphere s → left sphere s → hit an emitter), then weights the emission it
finds against MNEE.

For the sum to be unbiased, the two strategies have to agree, chain by chain, on which ones MNEE
owns. The first design re-ran the solver at (x1, y_hit) and matched roots. That turned out to be
the last source of bias (below). The final design decides ownership from the chain itself: MNEE
owns a chain exactly when J · A_light < MNEE_JAC_MAX (= 2, from the cut-off sweep below). Both strategies evaluate that test
with the same function on the same chain. The BSDF side no longer re-solves, which is also
cheaper. Near a fold J diverges, so the excluded chains are the ones where MNEE's MIS weight was
already close to zero. Leaving them to BSDF sampling is not free; the cut-off sweep below
measures what it costs.

### Cut-off sweep (fresh seeds)

MNEE_JAC_MAX was set to each value in turn (a temporary shader edit, restored afterwards). For
each: `caustic_mnee_vs_baseline` at 32 spp × 24 seeds on two fresh seed sets
(`GLINT_CAUSTIC_SEED0` = 1000 and 2000), and `caustic_unbiased` at 32 × 512 spp (seeds from
80 000) against a fresh baseline of 0.54578 ± 0.00095 (32 × 512 spp, seeds from 70 000). The
same seeds are used at every cut-off, so the rows compare like with like. Software adapter.

| Cut-off | MNEE variance, 32 spp | Equal spp | Equal time (var · t) | Equal time (spp-matched) | Bias vs fresh baseline |
|---|---|---|---|---|---|
| 0.25 | 0.158 / 0.171 | 4.53 / 3.96× | 2.08 / 2.01× | 1.78 / 1.80× | +0.00161 ± 0.00113 (+1.4σ) |
| 0.5 | 0.123 / 0.128 | 5.85 / 5.28× | 2.84 / 2.48× | 2.81 / 2.35× | +0.00080 ± 0.00109 (+0.7σ) |
| 1.0 (first shipped) | 0.105 / 0.108 | 6.82 / 6.27× | 3.31 / 2.77× | 3.39 / 2.67× | +0.00046 ± 0.00107 (+0.4σ) |
| **2.0 (shipped)** | **0.097 / 0.102** | **7.40 / 6.65×** | **3.72 / 3.06×** | **4.01 / 2.86×** | **+0.00054 ± 0.00109 (+0.5σ)** |
| 4.0 | 0.099 / 0.102 | 7.28 / 6.66× | 3.62 / 3.46× | 3.71 / 3.36× | +0.00049 ± 0.00110 (+0.4σ) |

Pairs are seed set 1000 / seed set 2000. Findings:

- Every cut-off is unbiased at this precision (all within 1.4σ).
- Variance falls as the cut-off rises up to about 2 and is flat from 2 to 4: the chains between
  J · A = 1 and 2 are still worth sampling with MNEE, the ones beyond carry little. 2.0 gives
  about 8% lower variance per sample than the first shipped 1.0 (0.099 against 0.107, mean of the
  two seed sets) at the same cost, so **the cut-off is now 2.0**; the tables in this note were
  re-measured with it.
- At the old cut-off of 1.0 the fresh seed set 2000 gave 2.67× at equal time, below the 3.1–3.4×
  first reported for it: one seed set is not enough for the equal-time figure, so it is quoted as
  a range over three seed sets below.

### Validation

| Check | Result |
|---|---|
| GPU roots vs f64 replica (14 fixed light points, floor point (0.3, 0, 0.1)) | identical root sets (2,2,2,2,2,2,2,2,0,2,2,2,2,2 roots) |
| Same 14 light points at four floor points (0.3, 0.1), (0.1, −0.05), (−0.25, 0.2), (0.35, −0.2) | GPU root-count code equals the f64 replica's and the f32 replica's exactly at all four (per-point codes 4769846, 2391484, 4782896, 1062936); covers counts 0, 1 and 2 |
| 68 floor points (the 4 above plus an 8 × 8 grid over x, z ∈ [−0.45, 0.45]) × 240 light points (the 14 above plus 226 random): 16 320 chains-per-pair counts, `tests/scripts/mnee_rootcheck` | GPU, f32 replica, f64 replica and a dense f64 ground truth (40 001 angles per pair, bisected, independent of the solver) agree on 16 208 pairs (7 811 with 0 roots, 2 217 with 1, 6 292 with 2), including the count of chains inside MNEE's domain. The other 112 are explained below; no missed and no doubled chain. Same result with the cut-off at 2.0 |
| Mean roots per light sample, same point | GPU 1.853, f64 replica 1.837 (1.276 before silhouette recovery) |
| Jacobian vs f64 central finite differences, 4 roots | agree to 5 significant digits (e.g. 1.31966 / 1.31966, 0.61238 / 0.61238) |
| Unbiasedness, ROI mean, 16 × 512 spp chunks (seeds from 50 000), cut-off 2 | baseline 0.54666 ± 0.00086; MNEE 0.54796 ± 0.00069 (difference +1.2σ). At cut-off 1: 0.54701 ± 0.00090 (+0.3σ) |
| Same, fresh seeds: 32 × 512 spp against a fresh 32 × 512 baseline, cut-off 2 | +0.00054 ± 0.00109 (+0.5σ) (cut-off sweep above) |
| Unbiasedness, MNEE + path guiding, cut-off 2 | 0.54811 ± 0.00072 (difference +1.3σ). At cut-off 1: 0.54802 ± 0.00089 (+1.1σ) |

### Equal-sample and equal-time comparison

`caustic_techniques` measures per-pixel luminance variance across 24 independent seeds, averaged
over the floor region under the water sphere (pixels x 48–80, y 74–88 of 128²). Times are render
plus readback per run on the software adapter (lavapipe), so the absolute times are indicative
only. Equal time means floor(32 · t_baseline / t_technique) spp. Cut-off 2; the original seeds
(0–23):

| Config | spp | Variance | Time (s) | var · t | Variance reduction |
|---|---|---|---|---|---|
| Baseline (NEE + BSDF, MIS) | 32 | 0.680 | 0.094 | 0.0640 | 1.00× |
| MNEE, equal spp | 32 | 0.102 | 0.201 | 0.0204 | 6.69× |
| **MNEE, equal time** | **14** | **0.209** | **0.089** | **0.0187** | **3.25×** |
| MNEE + guiding, equal spp | 32 | 0.113 | 0.244 | 0.0276 | 6.02× |
| MNEE + guiding, equal time | 12 | 0.278 | 0.101 | 0.0282 | 2.44× |

The same run on two more seed sets (`GLINT_CAUSTIC_SEED0` = 1000, 2000):

| Config | Seeds 0–23 | Seeds 1000–1023 | Seeds 2000–2023 | Range |
|---|---|---|---|---|
| MNEE, equal spp | 6.69× | 7.40× | 6.65× | 6.7–7.4× |
| **MNEE, equal time** | **3.25×** (14 spp) | **3.82×** (15 spp) | **3.09×** (15 spp) | **3.1–3.8×** |
| MNEE + guiding, equal spp | 6.02× | 7.24× | 6.88× | 6.0–7.2× |
| MNEE + guiding, equal time | 2.44× | 3.22× | 2.48× | 2.4–3.2× |

MNEE costs 2.0–2.1× the baseline per sample (the solver plus three visibility rays per chain;
unchanged by the cut-off). It removes 85–86% of the variance per sample, so it wins by 3.1–3.8×
at equal time. The equal-time figure moves between seed sets because the time-matched spp is an
integer (14 or 15) and the software-adapter timings vary by a few percent, so quote the range.
This is the measurable equal-time variance reduction the M6 acceptance criterion asks for. With
the old cut-off of 1 the same measurements gave 6.3–6.8× at equal spp and 2.7–3.4× at equal time.
Path guiding on its own is in `path-guiding.md`. Here it adds cost without adding to MNEE's
gain.

### Hardware timing (iPhone GPU)

`web/bench.html` (`GlintWeb.createBuiltin`, WebGPU in Safari) on one Apple iPhone, cut-off 2: the
full 128×128 frame, each mode's runs lengthened until one lasts at least 300 ms, median of 5.

| Mode | ms / sample | Cost vs baseline | spp / run | Runs (ms) |
|---|---|---|---|---|
| Baseline (NEE + BSDF) | 0.287 | 1.00× | 2048 | 587 / 584 / 587 / 587 / 590 |
| Manifold NEE | 0.403 | 1.40× | 1024 | 408 / 415 / 414 / 413 / 412 |
| Path guiding | 0.560 | 1.95× | 1024 | 570 / 566 / 574 / 576 / 573 |
| MNEE + guiding | 0.682 | 2.38× | 512 | 349 / 349 / 352 / 351 / 348 |

Runs within a mode agree to about 1%, and Safari's 1 ms timer rounding is under 0.3% of a run.
MNEE costs 1.40× per sample here, against about 2.0–2.1× on the software adapter.

**Derived, not measured on the phone:** the per-sample variance reduction is a property of the
estimator, so combining the software-adapter equal-sample figures (three seed sets, cut-off 2)
with these costs gives, at equal time on this iPhone: MNEE 6.65–7.40 / 1.40 ≈ **4.7–5.3×**,
MNEE + guiding 6.02–7.24 / 2.38 ≈ **2.5–3.0×**, and path guiding 0.93–1.03 / 1.95 ≈ **0.48–0.53×**.
Limits: one device and one session; the cost is for the full frame, while the variance is for the
floor region under the sphere.

Earlier phone runs are not used. The first version timed runs of 8 samples, which on the phone took
2–6 ms; Safari rounds `performance.now()` to 1 ms, so those were mostly rounding. The second
version (cut-off 1) gave a baseline of 0.25 or 0.38 ms on two runs of the same page, which is the
same rounding problem at a longer run, so its ratios were not used either.

### The bias investigation

The first GPU version was 4× better at equal samples but biased: +0.0083 ± 0.0011 (+7.5σ) on the
ROI mean. The reference was not the cause (independent baseline chunks agree), and neither were
the RNG, the root tolerance or the Jacobian step. Two defects were found and fixed, in this order:

1. **Missed roots at the silhouette.** Holding the floor point and light point fixed, the GPU
   found 1 root where the f64 replica found 2 at 8 of 14 light points. The missing root sat in the
   outermost bracket cell, whose grazing end sample failed the f32 ray-sphere test (the
   discriminant cancels to zero). Fixed by silhouette recovery (above). The root sets then
   matched, but the bias barely moved (+0.0079, +6.7σ). That fits the design: a root missed by
   both strategies drops out of both consistently.
2. **Ownership decided by two solver runs.** With MNEE alone (no MIS) the bias was +0.0067 ±
   0.0036. The Fresnel conventions, the 1/η² radiance factors and the BSDF pdfs all matched, and
   the Jacobian was exact, so the per-chain contributions were right. A per-block bias map put the
   significant excess in the caustic focus, where root pairs nearly merge. There, whether a pair
   exists depends on a tiny dip of g, and the two inlined solver call sites (the MNEE side and the
   BSDF-side re-solve) are not guaranteed to round identically in f32. Wherever MNEE found a root
   the re-solve did not, the chain was counted by both strategies. Fixed by the ownership test on
   the chain itself (above): bias +0.00035 ± 0.00125 (+0.3σ).

The lesson for GPU MIS: a weight that depends on a discrete decision (a root found or not) must be
computed so both strategies are guaranteed to reach the same decision. Recomputing it in two
places in f32 does not guarantee that.

### Limits

- Single spheres only: the planar reduction needs a sphere. Chains through two interfaces of
  general meshes need the stage 1 machinery (or Zeltner et al.'s specular manifold sampling) and
  are not handled.
- One sphere per chain: chains that pass through two spheres are not sampled by MNEE (BSDF
  sampling still finds them, at full weight).
- Megakernel only; off in spectral mode, where dispersion splits wavelengths.
- The solver skips the outermost 0.01% of the visible arc (phi_max carries a 1 − 1e−4 factor),
  but the BSDF side does not know about that strip: it gives an in-domain chain there the MIS
  weight that assumes MNEE could sample it, so that chain's energy is lost. The root check found
  156 such chains among 16 320 pairs. They graze the sphere, so Fresnel reflects almost all their
  light: together they carry 1.7e-7 of the caustic energy (f64), far below what the bias tests
  can see. On the software adapter the GPU's `asin` overshoots by up to 3e-4 of the arc, so its
  arc limit lies past the intended edge and it finds 112 of the 156 anyway (the 112 GPU-only
  roots in the root check; each matches a real chain to within 1e-4 rad). A different GPU will
  round differently. Not fixed: the effect is negligible, and an exact fix would test the chain's
  angle against phi_max on the BSDF side too.
- Timings in the equal-time table are from the software adapter. A hardware GPU changes the cost
  ratio, not the per-sample variance reduction; see the iPhone timing above.

## Stage 1: walk-based specular manifold sampling on the CPU (negative)

Kept as the record of what did not work. CPU reference: `glint-core/src/manifold.rs`.

### Method

Chain: x1 (diffuse floor point, fixed), x2 (sphere entry), x3 (sphere exit), y (light point, sampled).

- **Constraint.** Half-vector constraint of Jakob & Marschner 2012, Eqs. 6–7, at each of x2 and x3,
  projected to the tangent plane. Its zeros are the refractive chains. Newton's method on the sphere
  surfaces, with the Jacobian by central differences (Jakob & Marschner 2012, Eq. 2; Zeltner et al. 2020,
  Eq. 2).
- **Physical validity.** A converged root is accepted only if the chain enters from outside, leaves from
  inside, and both interactions obey Snell's law in the direction the chain follows. The half-vector form
  alone also admits back-facing roots (Zeltner et al. 2020, §4.4).
- **Generalized geometry factor.** G(x1 ↔ x2 ↔ x3 ↔ y) = |det P2 A⁻¹ B| · G(x1 ↔ x2) (Jakob & Marschner
  2012, Eq. 9). A = ∂C/∂(x2, x3), B = ∂C/∂y, G(x1 ↔ x2) = |n1·ω||n2·ω|/d².
- **Estimator.** Per light sample y: f_d/π · T · G · L_e · A_light · ⟨1/p_s⟩, where T = (1−R2)(1−R3).
  ⟨1/p_s⟩ is the geometric rediscovery count: fresh walks until one returns to the solution s found
  by the first walk (Zeltner et al. 2020, Alg. 2). This is unbiased for any seed distribution that
  reaches every solution.
- **Seeds.** x2 is where a uniform hemisphere ray from x1 meets the sphere. x3 is where a uniform
  downward ray from y meets the sphere. Uniform seeds over the whole sphere were tried first and
  failed (below).

### Validation

| Check | Result |
|---|---|
| Constructed chain is a root of C (residual) | < 1e-9 (test `constructed_chain_is_a_valid_root`) |
| Newton walks converge to valid chains | yes (test `walks_converge_to_valid_refractive_chains`) |
| G against finite-difference motion of the solution | rel. error < 1e-3 (test `generalized_geometry_matches_finite_difference_of_solution_map`) |
| Solid-angle identity dω/dA_y = G/cos1 | 0.132915 numeric vs 0.132913 analytic (test `solid_angle_relation_holds`) |
| Brute-force chains found by walks, visibility seeds | 15 of 15 (test `walks_find_brute_chains`) |
| Brute-force chains found by walks, uniform seeds | 1 of 15 in 20 000 walks each |
| Unbiasedness, floor point (0.2, 0, 0) | MNEE 0.8924 ± 0.0690 (400k samples), brute 0.8952 ± 0.0040 (5M) |
| Unbiasedness, floor point (0.3, 0, 0.1) | MNEE 2.1067 ± 0.1325 (400k), brute 2.2393 ± 0.0060 (5M) |

The MNEE expectation agrees with brute force within one standard error at both points.

### Equal-time result (negative)

Single-thread CPU, floor point (0.2, 0, 0), 200k samples each, albedo 0.8 (`checks::equal_time_efficiency_at_floor_centre`):

| Estimator | Mean | Variance / sample | Time / sample | var · t |
|---|---|---|---|---|
| MNEE (this work) | 0.7245 | 1382.7 | 15.7 µs | 2.16e-2 |
| Brute force, uniform hemisphere | 0.8735 | 78.4 | 0.11 µs | 8.56e-6 |

At equal time the MNEE estimator is about 2500× worse in var · t. The brute-force baseline here is uniform
hemisphere sampling, not the renderer's cosine-weighted BSDF sampling, so this is not yet the M6 baseline.
The GPU megakernel baseline is measured separately (`tests/caustic.rs`).

### Diagnosis

1. **Seeds.** Uniform seeds over the sphere almost never converge to the caustic chains: 1 of 15 brute-force
   chains was found in 20 000 walks. Visibility seeds fixed this (15 of 15).
2. **Variance of the rediscovery count.** ⟨1/p⟩ is geometric, so its variance grows like 1/p². With
   visibility seeds the per-walk success probability is still small (order 1e-3 measured with uniform
   seeds; not re-measured with visibility seeds), so single samples cost hundreds of walks and their
   contributions have heavy tails.
3. **Estimator choice.** The paper's unbiased variant (Alg. 2) pays this cost by design. Its biased variant
   (Alg. 3, Eq. 8) bounds the trial budget M and trades a small energy loss for much lower variance. That is
   the variant the paper reports for equal-time gains, so it is the next thing to try.

### Biased SMS sweep (Zeltner et al. 2020, Alg. 3)

Implemented as written in the paper (§4.3, Alg. 3): per light sample, run M walks from fresh seeds,
cluster the converged chains into unique solutions, and sum f · G · T · L_e · A over the unique set with
no reciprocal-probability weight. Floor point (0.2, 0, 0), albedo 0.8, 200k light samples per budget,
release build, compared against a 5M-sample brute-force reference (mean 0.89026).

| Budget M | Mean | Bias vs reference | Var/sample | Time/sample | var · t | Brute var·t ÷ this |
|---|---|---|---|---|---|---|
| 4 | 0.00349 | −0.8868 | 0.0024 | 20.5 µs | 4.8e-8 | 156 |
| 16 | 0.01351 | −0.8768 | 0.0093 | 81.7 µs | 7.6e-7 | 9.9 |
| 64 | 0.04959 | −0.8407 | 0.0353 | 340 µs | 1.2e-5 | 0.63 |
| 256 | 0.16573 | −0.7245 | 0.1133 | 1376 µs | 1.6e-4 | 0.048 |

Brute force at 200k samples: var 78.4, 0.10 µs/sample, var·t 7.5e-6.

**Result: negative.** The estimator is energy-losing: at M=256 it recovers under 19% of the reference.
The mean rises by roughly 3–4× per 4× increase in M, so most light samples never find the caustic
chain within the budget. The very low variance is real, but it is the variance of a value that is
mostly zero. The var·t ratios near 1 (M=64) are not an efficiency win, because the estimate is wrong by
94%. No budget gives an accurate estimate, so the equal-time comparison is not valid.

**Diagnosis.** The bottleneck is per-walk success probability, not the weighting. Both the biased and the
unbiased estimators depend on walks converging to the caustic chain. Until that success rate improves,
any SMS variant under-samples this scene.

### Walk diagnosis and the angle-difference constraint

Per-walk breakdown on visibility seeds (200k walks, floor point). The half-vector constraint converged
to a root for 98% of walks, but 96% of those roots were back-facing (the chain "enters" from inside the
sphere). Only 2% were valid chains. Of the light points, 87% had at least one valid chain, so most walk
failures are misses within solvable points, not missing solutions.

Two changes, following Zeltner et al. 2020 §4.4:

- **Angle-difference constraint (Eq. 12).** The incoming direction is refracted by Snell's law and
  compared with the actual outgoing direction in the vertex's spherical coordinates, with the polar axis
  on the propagation side. Back-facing roots disappear (0%). Total internal reflection uses the law of
  reflection as a smooth fallback, which avoids a singular Jacobian.
- **Newton backtracking line search.** Full Newton steps overshoot from random seeds. Halving the step
  until the residual decreases raises walk success for both constraints.

Paired walk success (same seeds, 200k): half-vector 8.7%, angle-difference 10.6%. A refraction-consistent
seed (x3 at the exit of the refracted ray through x2) did not help in either case.

### Biased SMS sweep, angle-difference constraint (Zeltner et al. 2020, Alg. 3)

Same setup as above (floor point (0.2, 0, 0), albedo 0.8, release build), 100k light samples per
row, against the 5M-sample brute-force reference (mean 0.89026). The table includes both constraints.

| Constraint | Budget M | Mean | Bias | Var/sample | Time/sample | var · t | Brute var·t ÷ this |
|---|---|---|---|---|---|---|---|
| Half-vector | 16 | 0.0492 | −0.841 | 0.034 | 94 µs | 3.2e-6 | 2.36 (invalid, mean is off) |
| Half-vector | 64 | 0.1584 | −0.732 | 0.108 | 399 µs | 4.3e-5 | 0.17 (invalid, mean is off) |
| Half-vector | 256 | 0.4697 | −0.421 | 0.195 | 1586 µs | 3.1e-4 | 0.024 (invalid, mean is off) |
| Angle-difference | 16 | 0.6788 | −0.211 | 0.140 | 663 µs | 9.3e-5 | 0.081 (invalid, mean is off) |
| Angle-difference | 64 | 0.8858 | −0.0045 | 0.0065 | 2572 µs | 1.7e-5 | 0.45 |
| Angle-difference | 256 | 0.8899 | −0.0004 | 0.0042 | 10066 µs | 4.3e-5 | 0.18 |

Brute force at 100k samples: var 77.7, 0.10 µs/sample, var·t 7.5e-6.

**Result.** The angle-difference constraint fixes the bias. At M=64 and M=256 the estimator is unbiased
within 0.5% and 0.04% of the reference, with per-sample variance about 10⁴× lower than brute force. The
remaining gap is cost: each sample takes 25–1300× longer than brute force, so at equal time the biased
estimator is still 2.2× (M=64) to 5.6× (M=256) less efficient. The best equal-time ratio is at M=64, which
is 0.45. This is a near miss, not a win. The constraint change is what made the estimator usable;
the walk cost per sample is now the limit.

### Walk cost (production walk)

Walk cost experiments, floor point, angle-difference constraint, 50k seeds:

- **Chord Newton** (Jacobian once per walk): success falls from 10.9% to 0.02%. Rejected.
- **Iteration cap 10** (instead of 40): success 8.7% vs 10.9%, cost per walk about a third lower.
- **Forward-difference Jacobian** (4 constraint evaluations instead of 8): same success at cap 10,
  about 22% cheaper per walk.

The production walk is now the forward-difference Newton walk with cap 10. Equal-time check of biased
SMS at M=64 (100k light samples, same reference and brute-force baseline as above):

| Walk | Mean | Bias | Var/sample | Time/sample | var · t | Brute var·t ÷ this |
|---|---|---|---|---|---|---|
| Central Newton, cap 40 | 0.8858 | −0.0045 | 0.0065 | 2572 µs | 1.7e-5 | 0.45 |
| Forward Newton, cap 10 (production) | 0.8812 | −0.0091 | 0.0083 | 1533 µs | 1.3e-5 | 0.66 |

Brute force: var 77.7, 0.11 µs/sample, var·t 8.4e-6.

**Result.** The cheaper walk improves equal-time efficiency by about 1.5× (brute/this 0.45 → 0.66), but the
biased estimator is still about 1.5× less efficient than brute force on this scene. It is now close
enough that the remaining gap may come from the sampler, not the walk: the brute-force baseline here is
uniform hemisphere sampling, which is much worse than cosine-weighted sampling, so the comparison in the
renderer may tip the other way. That comparison is next.

### Equal-time against cosine-weighted BSDF sampling

The renderer samples the BSDF cosine-weighted, so this is the baseline that matters for M6. It is
implemented at the floor point (`brute_cosine_estimate`): the Lambertian weight reduces to albedo times
transmittance times radiance on a hit. Same scene and albedo; 1M samples for the baseline, 100k for the
biased estimator.

| Estimator | Mean | Var/sample | Time/sample | var · t | Baseline var·t ÷ this |
|---|---|---|---|---|---|
| Cosine-weighted brute force (renderer baseline) | 0.8859 ± 0.0063 | 39.6 | 0.090 µs | 3.6e-6 | 1 |
| Biased SMS, angle-difference, M=64, production walk | 0.8812 | 0.0083 | 1510 µs | 1.3e-5 | 0.28 |

Reference mean from the uniform brute force (5M samples): 0.8903. The cosine baseline agrees within 1σ.

**Result.** Against the renderer's own sampling, biased SMS at M=64 is about 3.5× less efficient at equal
time. Its variance per sample is about 4,800× lower, but each sample costs about 17,000× more, so the cost
dominates. On this scene the manifold estimator does not beat the renderer's baseline. M6's acceptance
criterion (measurable equal-time variance reduction over baseline on the glass-and-water caustic) is not
met by these experiments.

### Walk-cost levers tried after the cosine comparison

- **Broyden updates** (Jacobian once, then rank-one secant updates per step): success 0% at cap 10 and
  0.5% at cap 20, against about 9–11% for forward Newton. The updates are applied in tangent coordinates
  that change between iterations, which likely breaks the secant model. Rejected.
- **Analytic Jacobian**: not implemented. Counting constraint evaluations per iteration (forward Jacobian
  4, residual 1, line search at least 1), removing the Jacobian's 4 would give at most about 1.7× per walk.
  The gap to the cosine baseline is about 3.5×, so the analytic Jacobian cannot close it on its own.

### Table-seeded biased SMS (conditional result)

Walks are seeded from solutions precomputed for a 9×9 grid of light points (128 unique solutions in total,
found with 300 walks per grid point). Each light sample's walks start from its nearest grid point's
solutions. Same floor point, 50k light samples per row; table build excluded from the per-sample time:

| Sampler | Mean | Bias | Var/sample | Time/sample | var · t |
|---|---|---|---|---|---|
| Table-seeded, M=16 | 0.88983 | −0.0004 | 0.0043 | 104 µs | 4.4e-7 |
| Table-seeded, M=64 | 0.88972 | −0.0005 | 0.0042 | 418 µs | 1.8e-6 |
| Fresh-seeded, M=16 | 0.6445 | −0.246 | 0.155 | 391 µs | 6.1e-5 |
| Fresh-seeded, M=64 | 0.8826 | −0.0076 | 0.0076 | 1554 µs | 1.2e-5 |

Table build: 0.59 s for 81 grid points, excluded above.

**Caveat, and why this is conditional.** The table depends on the shading point `x1`, so it must be rebuilt
for each floor point. Amortising the build over N light samples at that point gives, with the measured
numbers, time-weighted variance (var · total time) ≈ 4.5e-7 + 2.5e-3/N, against the cosine baseline's
3.6e-6 (which does not depend on N). Taking N ≈ 64, the samples a renderer would typically take at one
pixel, the table costs about 11× more than the baseline. It only wins for N of order 1000 at the current
build cost. A cheaper build (fewer walks per grid point) or sharing one table across nearby shading points
could change that. Neither has been measured.

**Result.** The table-seeded sampler is unbiased within noise at both budgets and about 8× more efficient
than the cosine baseline per sample, but only with the build cost amortised over about a thousand samples
per shading point. At renderer-typical per-point counts it loses. This is the strongest manifold result so
far and the first to beat the baseline at all, but it is not a practical win yet.

### Table build cost (amortisation test)

Table-seeded biased SMS at M=16, 20k light samples per row, floor point. Build time is amortised over 64
samples per shading point, as a renderer would with 64 samples per pixel:

| Walks per grid point | Build | Solutions | Bias | Sample time | Amortised time | var · t (amortised) |
|---|---|---|---|---|---|---|
| 20 | 0.035 s | 78 | −0.149 | 72 µs | 617 µs | 6.7e-5 |
| 40 | 0.068 s | 98 | −0.043 | 86 µs | 1155 µs | 3.9e-5 |
| 100 | 0.179 s | 116 | −0.003 | 96 µs | 2893 µs | 1.2e-5 |
| 300 | 0.619 s | 128 | −0.001 | 85 µs | 9755 µs | 4.1e-5 |

Cosine-weighted brute force baseline: var·t 3.6e-6.

**Result.** Cheaper tables miss solutions and become biased. The cheapest table that is accurate (100 walks per
grid point) still loses 3.2× to the baseline at 64 samples per shading point. The table-seeded sampler is
therefore not a win for a renderer at realistic sample counts. The only regime where it wins is about 1000
samples per shading point, which is not the renderer's operating point. Sharing one table across nearby
floor points was not tested. That is the only lever left, and it is a new, untested assumption.

### Stage 1 conclusion

No walk-based manifold sampler beat the cosine-weighted baseline at equal time at realistic
samples per point. The best per-sample result (table-seeded, about 8× better) did not survive
amortisation, because the walk's success probability, not the weighting, was the bottleneck. Stage 2
removed the walk entirely: on a sphere the symmetry gives a 1D search that finds every root
deterministically.

## References

- Jakob, W. & Marschner, S. 2012. Manifold Exploration. ACM TOG 31(4), article 58. Eqs. 2, 5–9.
- Zeltner, T., Georgiev, I. & Jakob, W. 2020. Specular Manifold Sampling for Rendering High-Frequency
  Caustics and Glints. ACM TOG 39(4), article 149. Eqs. 1–12, Algs. 1–3.
- Hanika, J., Droske, M. & Fascione, L. 2015. Manifold Next Event Estimation. Computer Graphics Forum
  34(4). Stage 2 follows its structure (sample the light point, solve for the specular chain, weight
  by the chain's Jacobian); the planar solver and the ownership test are specific to this work.
- Veach, E. & Guibas, L. 1995. Optimally Combining Sampling Techniques for Monte Carlo Rendering. The
  power heuristic used for the MIS partition.
