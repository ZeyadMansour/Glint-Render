# FLIP scores for the M5 denoiser comparison. Reads display-domain f32 images written by the
# `dump_heldout_images_for_flip` test (see docs/reports/M5.md). Usage: flip_score.py <dir>
import sys, numpy as np, flip_evaluator as flip
D = sys.argv[1]
W = 128
def load(name):
    a = np.fromfile(f"{D}/{name}.f32", dtype="<f4").reshape(W, W, 3)
    return np.clip(a, 0.0, 1.0).astype(np.float32)
print(f"{'scene':<15}{'noisy':>8}{'fallback':>10}{'neural':>9}   (FLIP, lower is better)")
for scene in ["cornell", "furnace-inside", "glass-edge", "glass-prism", "unseen-prism", "side-light", "checker-glass", "dim-tall-boxes", "dispersive-pair"]:
    ref = load(f"{scene}_reference")
    vals = {}
    for kind in ["noisy", "fallback", "neural"]:
        out = flip.evaluate(ref, load(f"{scene}_{kind}"), "LDR", computeMeanError=True)
        vals[kind] = float(out[1]) if isinstance(out, tuple) else float(out)
    print(f"{scene:<15}{vals['noisy']:>8.4f}{vals['fallback']:>10.4f}{vals['neural']:>9.4f}")
