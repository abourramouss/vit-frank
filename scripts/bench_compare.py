#!/usr/bin/env python3
"""Benchmark PyTorch vs IREE (custom WMMA dispatches) and plot inference times."""

import subprocess
import numpy as np
import json
import sys
import os

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(PROJ_DIR, "input", "x.npy")
IREE_BENCH = "/home/bourram/iree-install/bin/iree-benchmark-module"
VMFB = os.path.join(PROJ_DIR, "vit_cuda.vmfb")

# ── IREE benchmark ──────────────────────────────────────────────────────────
print(f"Running IREE benchmark ({N} reps)...")
result = subprocess.run([
    IREE_BENCH,
    f"--module={VMFB}",
    "--device=cuda",
    "--function=main",
    f"--input=1x3x224x224xf32=@{INPUT_PATH}",
    "--device_allocator=caching",
    f"--benchmark_repetitions={N}",
    "--benchmark_min_warmup_time=2.0",
    "--benchmark_format=json",
], capture_output=True, text=True)

iree_times = []
for bench in json.loads(result.stdout).get("benchmarks", []):
    if bench.get("run_type") == "iteration":
        iree_times.append(bench["real_time"])  # in ms

# ── PyTorch benchmark ───────────────────────────────────────────────────────
print(f"Running PyTorch benchmark ({N} reps)...")
torch_script = f"""
import torch, torchvision, numpy as np, time, json

model = torchvision.models.vit_b_16(weights='DEFAULT').eval().cuda()
x = torch.from_numpy(np.load('{INPUT_PATH}')).cuda()

# Warmup
with torch.no_grad():
    for _ in range(10):
        model(x)
torch.cuda.synchronize()

times = []
for _ in range({N}):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        model(x)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    times.append((t1 - t0) * 1000)

print(json.dumps(times))
"""
result = subprocess.run(["python3.8", "-c", torch_script],
                        capture_output=True, text=True)
torch_times = json.loads(result.stdout.strip())

# ── Stats ───────────────────────────────────────────────────────────────────
def stats(times, name):
    t = np.array(times)
    print(f"\n{name} ({len(t)} samples):")
    print(f"  Mean:   {t.mean():.2f} ms")
    print(f"  Median: {np.median(t):.2f} ms")
    print(f"  Std:    {t.std():.2f} ms")
    print(f"  Min:    {t.min():.2f} ms")
    print(f"  Max:    {t.max():.2f} ms")
    print(f"  P95:    {np.percentile(t, 95):.2f} ms")
    print(f"  P99:    {np.percentile(t, 99):.2f} ms")

stats(torch_times, "PyTorch (cuBLAS)")
stats(iree_times, "IREE O0 + custom WMMA dispatches")

# ── Plot ────────────────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Time series
    ax = axes[0]
    ax.plot(torch_times, label=f"PyTorch (median {np.median(torch_times):.1f} ms)", alpha=0.8, linewidth=0.8)
    ax.plot(iree_times, label=f"IREE+WMMA (median {np.median(iree_times):.1f} ms)", alpha=0.8, linewidth=0.8)
    ax.set_xlabel("Inference #")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("ViT-B/16 Inference Latency — Jetson Orin (sm_87)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Histogram
    ax = axes[1]
    bins = np.linspace(
        min(min(torch_times), min(iree_times)) - 1,
        max(max(torch_times), max(iree_times)) + 1,
        60
    )
    ax.hist(torch_times, bins=bins, alpha=0.6, label="PyTorch", edgecolor="black", linewidth=0.3)
    ax.hist(iree_times, bins=bins, alpha=0.6, label="IREE+WMMA", edgecolor="black", linewidth=0.3)
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title("Latency Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(PROJ_DIR, "bench_comparison.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")

except ImportError:
    print("\nmatplotlib not available, skipping plot")

# ── Save raw data ───────────────────────────────────────────────────────────
raw_path = os.path.join(PROJ_DIR, "bench_raw.json")
with open(raw_path, "w") as f:
    json.dump({"pytorch_ms": torch_times, "iree_wmma_ms": iree_times}, f)
print(f"Raw data saved to {raw_path}")
