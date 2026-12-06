"""How much model can one GPU run next to the recorder? Times three model shapes in bf16.

  python scripts/model_budget.py [--device 0]

1. A plain bf16 matmul, for the GPU's usable tensor throughput.
2. A per-frame spectrum transformer: the 3,264-column stitched spectrum cut into 51 patches of 64
   columns, 6 layers of width 256, 8 outputs (a learned first-level trigger). Frames per second at
   several batch sizes; the whole detector makes about 9,200 full frames/s (72 GB/s / 7.9 MB).
3. A decision encoder the size of Laya (ModernBERT-large class: 28 layers, width 1024, 512 tokens),
   standing in for a typed "decision model" that reads a text or JSON summary of a trigger candidate.
   Random weights: only the cost is measured, not what the model would decide.
"""
import argparse
import time

import torch
import torch.nn as nn


def bench(fn, iters=20, warm=5):
    with torch.inference_mode():
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


class SpectrumNet(nn.Module):
    def __init__(self, cols=3264, patch=64, width=256, layers=6, heads=8, outputs=8):
        super().__init__()
        self.patch, self.n = patch, cols // patch
        self.embed = nn.Linear(patch, width)
        self.pos = nn.Parameter(torch.zeros(1, self.n, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(width, outputs)

    def forward(self, spec):
        x = self.embed(spec[:, : self.n * self.patch].reshape(spec.shape[0], self.n, self.patch)) + self.pos
        return self.head(self.enc(x).mean(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.device}")
    bf = torch.bfloat16
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) on {torch.cuda.get_device_name(dev)}")

    n = 8192
    x, y = torch.randn(n, n, device=dev, dtype=bf), torch.randn(n, n, device=dev, dtype=bf)
    dt = bench(lambda: x @ y)
    print(f"bf16 matmul {n}^3: {2 * n**3 / dt / 1e12:.0f} TFLOP/s")
    del x, y

    net = SpectrumNet().to(dev, bf).eval()
    p = sum(q.numel() for q in net.parameters())
    for bs in (16, 128, 1024, 4096):
        s = torch.randn(bs, 3264, device=dev, dtype=bf)
        dt = bench(lambda: net(s))
        print(f"spectrum transformer ({p / 1e6:.1f} M params), batch {bs:5d}: {dt * 1e3:7.2f} ms per batch, "
              f"{bs / dt:10,.0f} frames/s")

    layer = nn.TransformerEncoderLayer(1024, 16, 4096, batch_first=True)
    enc = nn.TransformerEncoder(layer, 28, enable_nested_tensor=False).to(dev, bf).eval()
    p = sum(q.numel() for q in enc.parameters())
    for bs in (1, 8, 32):
        t = torch.randn(bs, 512, 1024, device=dev, dtype=bf)
        dt = bench(lambda: enc(t), iters=10)
        print(f"decision encoder ({p / 1e6:.0f} M params, 512 tokens), batch {bs:2d}: {dt * 1e3:6.1f} ms, "
              f"{bs / dt:6.0f} decisions/s")


if __name__ == "__main__":
    main()
