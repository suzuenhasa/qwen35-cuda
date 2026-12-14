#!/usr/bin/env python3
"""Generate dark-mode RTX 2070 benchmark chart for qwen35-cuda."""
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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
fig.suptitle(
    "qwen35-cuda — Zero-Python All-in-VRAM Qwen3.5-9B + 0.8B Speculative Engine on RTX 2070 (8 GB, sm_75)",
    fontsize=13.5, fontweight="bold", y=0.97, color="#f0f6fc"
)

# ---- Panel 1: Decode Speed Across Tasks (Solo vs Speculative) ----
tasks = ["Math-ODE\n(90.5% accept)", "Code-C++17\n(57.6% accept)", "Prose-Tech\n(42.8% accept)"]
x = np.arange(len(tasks))
w = 0.25

eager_tps = [52.81, 51.89, 52.03]
graph_tps = [53.26, 52.22, 53.21]
spec_tps  = [74.87, 55.20, 48.21]  # Best K per task: K=3, K=2, K=2
spec_lbls = ["74.9\n(K=3, 1.41x)", "55.2\n(K=2, 1.06x)", "48.2\n(K=2)"]

b1 = ax1.bar(x - w, eager_tps, width=w, color="#484f58", edgecolor="#6e7681", label="9B Solo (Eager, Q4_K_M)")
b2 = ax1.bar(x,     graph_tps, width=w, color="#388bfd", edgecolor="#79c0ff", label="9B Solo (CUDA Graph, ~93% GDDR6 peak)")
b3 = ax1.bar(x + w, spec_tps,  width=w, color="#3fb950", edgecolor="#7ee787", label="9B + 0.8B Speculative (100% Bit-Exact)")

for bar in b1:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, color="#8b949e")
for bar in b2:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.8, color="#79c0ff", fontweight="bold")
for bar, lbl in zip(b3, spec_lbls):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, lbl, ha="center", va="bottom", fontsize=8.8, color="#7ee787", fontweight="bold")

ax1.axhline(15.69, color="#d29922", linestyle="--", linewidth=1.3, alpha=0.85)
ax1.text(2.43, 17.5, "Qwen4-35B-A3B DFlash2 (PCIe MoE): 15.69 tok/s", ha="right", va="bottom", fontsize=8.5, color="#e3b341", fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(tasks, fontsize=10)
ax1.set_ylabel("Decode Throughput (tokens / sec)", fontsize=10.5, fontweight="bold")
ax1.set_title("100% Lossless Decode Throughput (128/128 Bit-Exact Parity, 8K ctx)", fontsize=11, pad=10, color="#c9d1d9")
ax1.set_ylim(0, 105)
ax1.grid(axis="y", alpha=0.5)
ax1.legend(loc="upper right", fontsize=8.5, facecolor="#0d1117", edgecolor="#30363d")

# Inset callout for 0.8B standalone speed (placed cleanly in open space above bars)
ax1.text(
    0.02, 0.97,
    "Draft Model Standalone:\nQwen3.5-0.8B (CUDA Graph)\n284.7 tok/s decode | 1,166 tok/s prefill",
    transform=ax1.transAxes, va="top", ha="left", fontsize=8.4,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#1f2937", edgecolor="#388bfd", alpha=0.95),
    color="#e6edf3"
)

# ---- Panel 2: 8 GB RTX 2070 VRAM Budget Breakdown ----
segments = [
    ("Qwen3.5-9B Weights + 8K INT8 KV\n+ DeltaNet Trace (Host-RAM embd)", 5.00, "#388bfd"),
    ("Qwen3.5-0.8B Draft Weights + 8K KV\n(Tied GPU embd, zero-sync)",     0.59, "#3fb950"),
    ("Windows WDDM + CUDA Context",                                         1.94, "#6e7681"),
    ("Free VRAM Headroom",                                                  0.47, "#238636"),
]

bottom = 0.0
bar_x = 0.35
bar_w = 0.42
for lbl, val, col in segments:
    ax2.bar(bar_x, val, width=bar_w, bottom=bottom, color=col, edgecolor="#0d1117", linewidth=1.2)
    mid = bottom + val / 2.0
    if val >= 0.55:
        ax2.text(bar_x, mid, f"{val:.2f} GiB", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#ffffff")
    else:
        ax2.text(bar_x, mid, f"{val:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff")
    # Right-side annotation
    ax2.annotate(
        lbl,
        xy=(bar_x + bar_w/2, mid),
        xytext=(bar_x + bar_w/2 + 0.08, mid),
        va="center", ha="left", fontsize=8.6, color="#c9d1d9",
        arrowprops=dict(arrowstyle="-", color="#484f58", lw=0.9)
    )
    bottom += val

ax2.axhline(8.0, color="#f85149", linestyle=":", linewidth=1.2)
ax2.text(bar_x, 8.12, "8.00 GiB RTX 2070 Ceiling", ha="center", va="bottom", fontsize=9, color="#ff7b72", fontweight="bold")

ax2.set_xlim(0.0, 1.85)
ax2.set_ylim(0, 8.8)
ax2.set_xticks([])
ax2.set_ylabel("GPU VRAM Footprint (GiB)", fontsize=10.5, fontweight="bold")
ax2.set_title("Both Models Co-Resident in 8 GB VRAM (3.6s + 0.7s Cold Load)", fontsize=11, pad=10, color="#c9d1d9")
ax2.grid(axis="y", alpha=0.4)

fig.text(
    0.5, 0.015,
    "RTX 2070 (8 GB GDDR6, measured 302.3 GB/s CUDA copy peak, Turing sm_75) | BCF lane-indexed SoA K-quants + __dp4a + 4-Warp Shared-KV INT8 GQA (47.9 dB SNR) + CUDA Graphs",
    ha="center", fontsize=8.5, color="#8b949e"
)

plt.tight_layout(rect=[0, 0.04, 1, 0.93])
plt.savefig("/home/suzunik/qwen35-cuda/qwen35_cuda_rtx2070.png", dpi=170)
print("Saved /home/suzunik/qwen35-cuda/qwen35_cuda_rtx2070.png")
