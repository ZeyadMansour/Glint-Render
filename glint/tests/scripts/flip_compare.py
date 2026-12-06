#!/usr/bin/env python3
"""Perceptual error between two linear-RGB PFM images with NVIDIA FLIP.

Uses the reference implementation `flip-evaluator` (NVIDIA, BSD-3; Andersson et al.,
"FLIP: A Difference Evaluator for Alternating Images", HPG 2020). Inputs are
linear HDR, so FLIP's HDR pipeline is used with tone mapping by FLIP itself.

Usage: flip_compare.py TEST.pfm REFERENCE.pfm [--error-map OUT.png] [--max-mean T]

--max-mean T exits with status 1 when the mean FLIP error exceeds T (CI regression gate).
Requires: pip install flip-evaluator numpy
"""
import struct
import sys

import numpy as np


def read_pfm(path):
    with open(path, "rb") as f:
        header = f.readline().strip()
        if header != b"PF":
            raise SystemExit(f"{path}: not a colour PFM")
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(w * h * 12), dtype="<f4" if scale < 0 else ">f4")
    return data.reshape(h, w, 3)[::-1].astype(np.float32)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    test, ref = read_pfm(sys.argv[1]), read_pfm(sys.argv[2])
    if test.shape != ref.shape:
        raise SystemExit(f"shape mismatch {test.shape} vs {ref.shape}")
    import flip_evaluator as flip

    error_map, mean_error, *_ = flip.evaluate(
        np.clip(ref, 0, None), np.clip(test, 0, None), "HDR", inputsRGB=False, computeMeanError=True
    )
    mean = float(mean_error)
    print(f"FLIP mean {mean:.5f}")
    if "--error-map" in sys.argv:
        out = sys.argv[sys.argv.index("--error-map") + 1]
        from PIL import Image

        Image.fromarray((np.clip(error_map, 0, 1) * 255).astype(np.uint8)).save(out)
        print(f"error map: {out}")
    if "--max-mean" in sys.argv:
        limit = float(sys.argv[sys.argv.index("--max-mean") + 1])
        if mean > limit:
            raise SystemExit(f"FLIP regression: {mean:.5f} > {limit}")


if __name__ == "__main__":
    main()
