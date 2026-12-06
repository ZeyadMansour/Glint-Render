# Benchmarks

## Methodology (applies from M1)

* Report hardware (GPU, driver, OS, browser version) with every number.
* Warm up for 2 s before measuring; report the median of 5 runs.
* Metrics: rays/s (primary + secondary), ms per sample per megapixel, peak GPU
  memory, BVH build time, scene load time.
* Native numbers use `glint bench` (M1+) with `timestamp-query` where
  available. Web numbers come from the demo's benchmark mode.
* Software adapters (lavapipe, SwiftShader) are for correctness only and must
  never be quoted as performance.

## M0 sanity numbers (software adapter, correctness only)

| Run | Adapter | Result |
|---|---|---|
| `glint selftest` (1,048,576 hashes) | lavapipe (LLVM 20, Mesa 25.2.8), Vulkan | 0 mismatches, ~30 ms total incl. compile + readback |
| `glint hello` 640×360 × 64 spp | lavapipe | ~108 ms |
| browser self-test (1,048,576 hashes) | Chromium headless, SwiftShader WebGPU | 0 mismatches, ~92 ms |

## M1 (software adapter, correctness only; CPU was shared with a Mitsuba render)

llvmpipe (LLVM 20.1.2, Mesa 25.2.8), Vulkan, 256×256, `glint render`:

| Scene | spp | BVH | Brute force |
|---|---|---|---|
| Cornell box (44 triangles + sphere) | 64 | 1.74 s | 1.40 s |
| Random triangle soup (3000 triangles) | 16 | 1.65 s | 16.6 s |

The BVH pays off roughly 10× at 3000 triangles and is neutral at 44. Relative
numbers only: never quote software-adapter timings as performance. Real GPU
numbers come from `glint render --json` (see M4 below).

## M4: device throughput (measured)

Metric: megapixel-samples per second (Mpx·spp/s), from `glint render --json`
(wall time of the render plus readback). Each figure is a single run; expect 5–10%
variation between runs.

| Device | Scene | Mode | Tile px | ms / sample | Mpx·spp/s |
|---|---|---|---|---|---|
| iPhone (Apple GPU, Safari 27) | Sponza courtyard 512×340 | ray-traced (1 bounce) | 512 | 1.75 | 99.5 |
| iPhone (Apple GPU, Safari 27) | Sponza courtyard 512×340 | preview (2 bounces) | 512 | 1.91 | 91.1 |
| iPhone (Apple GPU, Safari 27) | Sponza courtyard 512×340 | full (default bounces) | 512 | 2.06 | 84.5 |
| iPhone (Apple GPU, Safari 27) | Sponza courtyard 512×340 | full (M2 config, 128 px tiles) | 128 | 3.19 | 54.6 |
| llvmpipe (CPU, Vulkan, software) | Cornell 256×256 | megakernel, 32 bounces | 128 | — | 1.08 |
| llvmpipe (CPU, Vulkan, software) | Cornell 256×256 | wavefront, 32 bounces | 128 | — | 0.94 |

**Speedup over M2, measured:** 84.5 / 54.6 = 1.55× on the iPhone for full-quality
Sponza, from the tile size alone. The image is unchanged (bit-exact across tile sizes on
Cornell).

**Rays per second (GPU counter).** `glint render --count-rays --json` counts every
scene intersection query on the GPU (megakernel only). The counter is a separate kernel
variant with one extra storage buffer, so the default kernel keeps the baseline storage
count. Counts are exact: a diffuse quad with NEE off gives 2 queries per pixel-sample, and
the test checks that. Cornell 256×256 at 64 spp on llvmpipe: 21,233,811 rays in 2.2 s, about
9.6 M rays/s (software renderer, counting build). The count scales linearly with samples
(5.31 M at 16 spp, 21.23 M at 64 spp).

**What this does not yet show.** The brief asks for rays per second on three GPU
classes. Only two classes are available here: the Apple GPU on the iPhone, and the
llvmpipe software renderer, which is not a GPU. **iPhone (Apple GPU, Safari 27), counting build:** Sponza courtyard 512×340, full quality,
32 samples: 8,645,512 rays in 86.0 ms, **100.5 M rays/s**, 1.55 rays per pixel per sample.
The counting build adds a per-pixel write, and this run was a single run that includes some
warm-up, so the time is higher than the default build's 2.06 ms per sample (66 ms for 32
samples). Use the default build's timing for speed and this figure for ray throughput.

### Wide BVH: tried, reverted

A four-wide BVH (child slots widened in place, nodes 160 bytes instead of 32) was built and
passed every GPU test. On the iPhone, full-quality Sponza 512×340 took 3.31 ms per sample,
against 2.06 ms for the binary BVH: about 60% slower. Larger nodes cost more memory bandwidth
than the saved traversal steps. The traversal was reverted (commit 5f63ce8); a more compact
wide layout would be the next thing to try.

### Compact 4-wide BVH: tried, reverted

A compact layout (64-byte nodes, child boxes quantised to bytes inside the node box, rounded
outward) passed every GPU test. On the iPhone, full-quality Sponza 512×340 took 5.03 ms per
sample, against 2.06 ms for the binary BVH: about 2.4× slower. Both wide attempts lost on this
device, so the traversal stays binary. The likely cause is extra decoding work per node
visited, outweighing the saved traversal steps. Reverted in the commit after 3085e97.

### Where traversal time goes (Sponza courtyard, binary BVH)

Diagnostic `diagnose_sponza_traversal_work` (ignored test in `glint-io`), 64×64 primary rays
through the courtyard view: per ray, about **184 box tests**, **60 interior-node visits** and
only **5 triangle tests**. The time is in walking the tree and fetching nodes, not in
triangle intersection. Wider nodes cut the number of steps, but each step fetches a larger
node, which is why both wide layouts lost on the iPhone. Future traversal work should reduce
node bytes or box tests per ray, not triangle tests.

### Quantized BVH nodes (16 bytes) — awaiting device run

Each tree (per prototype BLAS and the TLAS) is encoded as two frame records followed by 16-byte
nodes: 16-bit box fractions of the tree frame, one extra quantization step of margin on each side
(so f32 decode rounding cannot shrink a box). Traversal fetches half the bytes per node. Tests:
core quantized-vs-brute ray test, shader layout, and the 30 GPU validation tests all pass on
llvmpipe. Device timings: pending (iPhone Sponza `Full` and `Rays` runs on the republished pages).

### Quantized BVH nodes (16 bytes): measured on iPhone, reverted

Device (Safari 27, Apple GPU, Sponza, same configuration as the 512 px-tile rows above):

| Config | Before (32-byte nodes) | Quantized (16-byte nodes) |
|---|---|---|
| Full, ms/sample | 2.06 | 2.22 |
| Ray-traced, ms/sample | 1.75 | 1.88 |
| Rays, M rays/s (512×340, 32 spp) | 100.5 | 100.5 (97.1–102.9 range) |

Halving the bytes per node did not raise ray throughput, and frame-space decoding made the
frame slower. Node bandwidth is not the limit on this GPU. Reverted to the 32-byte layout.
