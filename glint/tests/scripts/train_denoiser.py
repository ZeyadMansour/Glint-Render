#!/usr/bin/env python3
"""Train the M5 neural denoiser on Glint's own renders and export its weights.

Data: `glint dataset` files (see crates/glint-cli/src/main.rs, cmd_dataset). Each pixel has
13 floats: noisy radiance RGB, albedo RGB, shading normal XYZ, hit distance, reference RGB.

Model (display-referred, residual): input = 10 channels (display-mapped noisy RGB, albedo,
normal remapped to [0,1], depth d/(1+d)); a stack of 3x3 convolutions with dilations
1, 2, 4, 8, 1 and ReLU; a final 3x3 conv to RGB; output = noisy display + residual.
Display mapping everywhere: Reinhard x/(1+x), then gamma 1/2.2 (the same as the Rust side).

Writes:
  crates/glint-gpu/data/denoise_v1.bin       weights (format below)
  crates/glint-gpu/tests/data/denoise_nn_testvec.bin  one input and its PyTorch output

Weight file (little-endian): b"GLNW", u32 version=1, u32 layer count, then per layer six u32
(cin, cout, dilation, relu, weight offset, bias offset; offsets in f32 units into the blob),
then the f32 blob. Weight layout: w[((co*cin + ci)*3 + ky)*3 + kx], then bias[co].

Usage: train_denoiser.py TRAIN.bin HELDOUT.bin [--steps N]
"""
import argparse
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

LAYERS = [(17, 32, 1, 1), (32, 32, 2, 1), (32, 32, 4, 1), (32, 32, 8, 1), (32, 32, 1, 1), (32, 3, 1, 0)]
REPO = Path(__file__).resolve().parents[2]


def read_dataset(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"GLDS", "not a Glint dataset"
    version, count, w, h = struct.unpack("<4I", raw[4:20])
    assert version == 2, "dataset version 2 (20 floats per pixel) is required"
    data = np.frombuffer(raw, dtype="<f4", offset=20).reshape(count, h, w, 20)
    return data, w, h


def display(x):
    x = np.maximum(x, 0.0)
    return (x / (1.0 + x)) ** (1.0 / 2.2)


def features(scenes):
    """(N,H,W,17) inputs and (N,H,W,3) reference display targets.

    Inputs: display noisy RGB, first-hit albedo, normal, depth; then the through-glass albedo,
    normal and depth (the two guide sets of the M5 denoiser).
    """
    noisy = display(scenes[..., 0:3])
    albedo = scenes[..., 3:6]
    normal = scenes[..., 6:9] * 0.5 + 0.5
    depth = scenes[..., 9:10]
    depth = depth / (1.0 + depth)
    glass_albedo = scenes[..., 10:13]
    glass_normal = scenes[..., 13:16] * 0.5 + 0.5
    glass_depth = scenes[..., 16:17]
    glass_depth = glass_depth / (1.0 + glass_depth)
    x = np.concatenate(
        [noisy, albedo, normal, depth, glass_albedo, glass_normal, glass_depth], axis=-1
    ).astype(np.float32)
    target = display(scenes[..., 17:20]).astype(np.float32)
    return x, target


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList()
        for i, (cin, cout, dil, relu) in enumerate(LAYERS):
            self.convs.append(nn.Conv2d(cin, cout, 3, padding=dil, dilation=dil, padding_mode="zeros"))
        self.relus = [bool(r) for (_, _, _, r) in LAYERS]

    def forward(self, x):  # x: (B, 10, H, W)
        y = x
        for conv, relu in zip(self.convs, self.relus):
            y = conv(y)
            if relu:
                y = torch.relu(y)
        return x[:, 0:3] + y  # residual on the noisy display image


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else -10.0 * math.log10(mse)


def evaluate(net, x, target):
    net.eval()
    with torch.no_grad():
        out = net(torch.from_numpy(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    net.train()
    return np.mean([psnr(o, t) for o, t in zip(out, target)]), out


def export(net, weights_path, testvec_path, x_sample):
    blob, header = [], []
    offset = 0
    tensors = []
    for conv, (cin, cout, dil, relu) in zip(net.convs, LAYERS):
        w = conv.weight.detach().cpu().numpy().astype("<f4").reshape(-1)
        b = conv.bias.detach().cpu().numpy().astype("<f4").reshape(-1)
        header.append((cin, cout, dil, relu, offset, offset + w.size))
        tensors += [w, b]
        offset += w.size + b.size
    blob = np.concatenate(tensors).astype("<f4")
    out = bytearray(b"GLNW")
    out += struct.pack("<II", 1, len(LAYERS))  # GLNW version 1: layer records follow
    for h in header:
        out += struct.pack("<6I", *h)
    out += blob.tobytes()
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(bytes(out))

    # Test vector (GLNT version 2): input (H,W,C) and output (H,W,3) from PyTorch, float32.
    x = x_sample.astype("<f4")
    net.eval()
    with torch.no_grad():
        y = net(torch.from_numpy(x_sample).permute(2, 0, 1)[None]).permute(0, 2, 3, 1)[0].numpy().astype("<f4")
    h, w = x.shape[:2]
    channels = x.shape[2]
    tv = bytearray(b"GLNT") + struct.pack("<IIII", 2, w, h, channels) + x.tobytes() + y.tobytes()
    testvec_path.parent.mkdir(parents=True, exist_ok=True)
    testvec_path.write_bytes(bytes(tv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("heldout")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-weight", type=float, default=0.0,
                    help="weight of an L1 term on image gradients (edge-aware loss)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(4)

    # `train` may be a comma-separated list of dataset files (chunks dumped with different seeds).
    parts = [read_dataset(p) for p in args.train.split(",")]
    w, h = parts[0][1], parts[0][2]
    assert all(p[1] == w and p[2] == h for p in parts), "chunk sizes differ"
    scenes = np.concatenate([p[0] for p in parts], axis=0)
    x_tr, y_tr = features(scenes)
    scenes_h, _, _ = read_dataset(args.heldout)
    x_ho, y_ho = features(scenes_h)
    print(f"train {len(x_tr)} scenes {w}x{h}; heldout {len(x_ho)} scenes", flush=True)

    net = Net()
    print("parameters:", sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    c = args.crop
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(x_tr), args.batch)
        ys = rng.integers(0, h - c + 1, args.batch)
        xs = rng.integers(0, w - c + 1, args.batch)
        bx = np.stack([x_tr[i, y:y + c, xx:xx + c] for i, y, xx in zip(idx, ys, xs)])
        by = np.stack([y_tr[i, y:y + c, xx:xx + c] for i, y, xx in zip(idx, ys, xs)])
        xb = torch.from_numpy(bx).permute(0, 3, 1, 2)
        yb = torch.from_numpy(by).permute(0, 3, 1, 2)
        pred = net(xb)
        loss = (pred - yb).abs().mean()
        if args.grad_weight > 0:
            gx = lambda t: t[..., :, 1:] - t[..., :, :-1]
            gy = lambda t: t[..., 1:, :] - t[..., :-1, :]
            loss = loss + args.grad_weight * ((gx(pred) - gx(yb)).abs().mean()
                                              + (gy(pred) - gy(yb)).abs().mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            p, _ = evaluate(net, x_ho[:8], y_ho[:8])
            print(f"step {step:5d} loss {loss.item():.4f} heldout PSNR(8 scenes) {p:.2f} dB "
                  f"[{time.time() - t0:.0f} s]", flush=True)

    p_all, _ = evaluate(net, x_ho, y_ho)
    print(f"final heldout PSNR (all {len(x_ho)} scenes, display domain): {p_all:.2f} dB", flush=True)
    export(net, REPO / "crates/glint-gpu/data/denoise_v1.bin",
           REPO / "crates/glint-gpu/tests/data/denoise_nn_testvec.bin", x_ho[0, :32, :32])
    torch.save(net.state_dict(), REPO / "tests/scripts/denoise_v1.pt")
    print("exported weights and test vector", flush=True)


if __name__ == "__main__":
    main()
