#!/usr/bin/env python3
"""Generate 3-panel dark-mode RTX 2070 benchmark chart for qwen35-cuda (Decode + TC Prefill + VRAM)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#c9d1d9",
    "ytick.color":      "#c9d1d9",
    "text.color":       "#e6edf3",
    "grid.color":       "#21262d",
    "font.family":      "DejaVu Sans",
})

fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3, figsize=(18.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.15, 0.95]}
)
fig.suptitle(
    "qwen35-cuda — Zero-Python All-in-VRAM Qwen3.5-9B + 0.8B Engine on RTX 2070 (8 GB, Turing sm_75)",
    fontsize=13.5, fontweight="bold", y=0.97, color="#f0f6fc"
)

# ---- Panel 1: Lossless Decode Throughput ----
tasks = ["Math-ODE\n(90.5% accept)", "Code-C++17\n(60.3% accept)", "Prose-Tech\n(45.5% accept)"]
x = np.arange(len(tasks))
w = 0.26

eager_tps = [52.81, 53.46, 52.03]
graph_tps = [53.26, 52.46, 53.21]
spec_tps  = [74.87, 57.79, 48.75]
spec_lbls = ["74.9\n(K=3, 1.41x)", "57.8\n(K=2, 1.10x)", "48.8\n(K=2)"]

b1 = ax1.bar(x - w, eager_tps, width=w, color="#484f58", edgecolor="#6e7681", label="9B Solo (Eager)")
b2 = ax1.bar(x,     graph_tps, width=w, color="#388bfd", edgecolor="#79c0ff", label="9B Solo (CUDA Graph)")
b3 = ax1.bar(x + w, spec_tps,  width=w, color="#3fb950", edgecolor="#7ee787", label="9B + 0.8B Spec (100% Bit-Exact)")

for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, color="#8b949e")
for bar in b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.4, color="#79c0ff", fontweight="bold")
for bar, lbl in zip(b3, spec_lbls):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, lbl, ha="center", va="bottom", fontsize=8.4, color="#7ee787", fontweight="bold")

ax1.axhline(15.69, color="#d29922", linestyle="--", linewidth=1.2, alpha=0.85)
ax1.text(2.42, 17.5, "Qwen4-35B-A3B DFlash2: 15.69 tok/s", ha="right", va="bottom", fontsize=8.0, color="#e3b341", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(tasks, fontsize=9.5)
ax1.set_ylabel("Decode Throughput (tokens / sec)", fontsize=10, fontweight="bold")
ax1.set_title("100% Lossless Decode (128/128 Bit-Exact, 8K ctx)", fontsize=10.8, pad=10, color="#c9d1d9")
ax1.set_ylim(0, 108)
ax1.grid(axis="y", alpha=0.5)
ax1.legend(loc="upper right", fontsize=8.0, facecolor="#0d1117", edgecolor="#30363d")
ax1.text(
    0.02, 0.97,
    "Draft Standalone (0.8B):\n284.7 tok/s decode\n7,622 tok/s pp512 prefill",
    transform=ax1.transAxes, va="top", ha="left", fontsize=8.1,
    bbox=dict(boxstyle="round,pad=0.38", facecolor="#1f2937", edgecolor="#388bfd", alpha=0.95),
    color="#e6edf3"
)

# ---- Panel 2: Turing FP16 Tensor-Core Prefill (9B) ----
pf_labels = ["pp44\n(dp4a M=8)", "pp44\n(TC-HMMA)", "pp512\n(TC-HMMA)", "pp1024\n(TC-HMMA)", "pp2048\n(TC-HMMA)"]
pf_vals   = [152.0, 385.4, 1124.0, 1062.3, 979.2]
pf_cols   = ["#484f58", "#58a6ff", "#a371f7", "#8957e5", "#6e40c9"]
pf_x      = np.arange(len(pf_labels))

bars2 = ax2.bar(pf_x, pf_vals, width=0.58, color=pf_cols, edgecolor="#c9d1d9", linewidth=0.7)
for bar, val in zip(bars2, pf_vals):
    tag = f"{val:,.0f}\n(7.4x)" if val > 1100 else f"{val:,.0f}"
    ax2.text(bar.get_x() + bar.get_width()/2, val + 22, tag, ha="center", va="bottom",
             fontsize=8.6, fontweight="bold", color="#e6edf3" if val > 200 else "#8b949e")

ax2.set_xticks(pf_x)
ax2.set_xticklabels(pf_labels, fontsize=8.6)
ax2.set_ylabel("9B Prompt Prefill (tokens / sec)", fontsize=10, fontweight="bold")
ax2.set_title("Qwen3.5-9B Turing FP16 Tensor-Core Prefill", fontsize=10.8, pad=10, color="#c9d1d9")
ax2.set_ylim(0, 1340)
ax2.grid(axis="y", alpha=0.5)
ax2.text(
    0.03, 0.96,
    "pp44 TTFT: 290 ms -> 114 ms (2.5x)\npp512: 455 ms | pp2048: 2.09 s\nFP16-in / FP32-acc HMMA (rel_L2=3e-4)",
    transform=ax2.transAxes, va="top", ha="left", fontsize=8.1,
    bbox=dict(boxstyle="round,pad=0.38", facecolor="#1f2937", edgecolor="#a371f7", alpha=0.95),
    color="#e6edf3"
)

# ---- Panel 3: 8 GB RTX 2070 VRAM Budget Breakdown ----
segments = [
    ("Qwen3.5-9B + 8K INT8 KV\n+ M=512 TC Prefill Buffers", 5.16, "#388bfd"),
    ("Qwen3.5-0.8B Draft + 8K KV\n(Tied GPU embd)",          0.67, "#3fb950"),
    ("Windows WDDM + cuBLAS",                                 1.67, "#6e7681"),
    ("Free VRAM Headroom",                                    0.50, "#238636"),
]

bottom = 0.0
bar_x = 0.28
bar_w = 0.40
for lbl, val, col in segments:
    ax3.bar(bar_x, val, width=bar_w, bottom=bottom, color=col, edgecolor="#0d1117", linewidth=1.2)
    mid = bottom + val / 2.0
    txt = f"{val:.2f} GiB" if val >= 0.60 else f"{val:.2f}"
    ax3.text(bar_x, mid, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#ffffff")
    ax3.annotate(
        lbl,
        xy=(bar_x + bar_w/2, mid),
        xytext=(bar_x + bar_w/2 + 0.07, mid),
        va="center", ha="left", fontsize=8.1, color="#c9d1d9",
        arrowprops=dict(arrowstyle="-", color="#484f58", lw=0.9)
    )
    bottom += val

ax3.axhline(8.0, color="#f85149", linestyle=":", linewidth=1.2)
ax3.text(bar_x, 8.12, "8.00 GiB RTX 2070", ha="center", va="bottom", fontsize=8.8, color="#ff7b72", fontweight="bold")
ax3.set_xlim(0.0, 1.85)
ax3.set_ylim(0, 8.85)
ax3.set_xticks([])
ax3.set_ylabel("GPU VRAM Footprint (GiB)", fontsize=10, fontweight="bold")
ax3.set_title("Both Models Co-Resident in 8 GB", fontsize=10.8, pad=10, color="#c9d1d9")
ax3.grid(axis="y", alpha=0.4)

fig.text(
    0.5, 0.015,
    "RTX 2070 (8 GB GDDR6, Turing sm_75) | BCF lane-indexed SoA __dp4a Decode + Turing FP16 HMMA Tensor-Core Prefill + 4-Warp Shared-KV INT8 GQA (47.9 dB SNR) + CUDA Graphs",
    ha="center", fontsize=8.4, color="#8b949e"
)

plt.tight_layout(rect=[0, 0.04, 1, 0.93])
plt.savefig("/home/suzunik/qwen35-cuda/qwen35_cuda_rtx2070.png", dpi=170)
print("Saved /home/suzunik/qwen35-cuda/qwen35_cuda_rtx2070.png")
