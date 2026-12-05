#!/usr/bin/env python3

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.home() / "dev/article2-evidence"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

def load(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))

formal = load("slo_formal_summary.csv")
prom = load("prometheus_summary.csv")
kernels = load("nsys_kernel_families.csv")

assert len(formal) == 18
assert len(prom) == 18

configs = ["default", "b8192_s96"]
labels = ["Default 2048/256", "Tuned 8192/96"]
colors = ["#64748b", "#0d9488"]
rates = [32, 34, 36]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "figure.facecolor": "white",
    "axes.axisbelow": True,
    "svg.fonttype": "none",
})

def values(rows, config, rate, metric):
    result = [
        float(r[metric]) for r in rows
        if r["config"] == config
        and float(r["rate"]) == rate
    ]
    assert len(result) == 3
    return result

def line(ax, rows, metric):
    for c, label, color in zip(
        configs, labels, colors
    ):
        groups = [
            values(rows, c, r, metric)
            for r in rates
        ]
        means = [st.mean(g) for g in groups]
        sd = [st.stdev(g) for g in groups]

        ax.errorbar(
            rates, means, yerr=sd,
            marker="o", linewidth=2,
            capsize=4, label=label,
            color=color
        )

        for rate, group in zip(rates, groups):
            ax.scatter(
                [rate]*len(group), group,
                color=color, alpha=.4, s=18
            )

    ax.set_xticks(rates)
    ax.set_xlabel("Offered requests/sec")
    ax.legend(frameon=False)

def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print("Saved:", name)

# Figure 1: Raw throughput vs SLO goodput
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

line(axes[0], formal, "throughput")
axes[0].set_title("Raw request throughput")
axes[0].set_ylabel("Completed requests/sec")
axes[0].set_ylim(0, 38)

line(axes[1], formal, "primary_goodput")
axes[1].set_title("Primary SLO goodput")
axes[1].set_ylabel("SLO-qualified requests/sec")
axes[1].set_ylim(0, 38)

save(fig, "01_throughput_vs_goodput")

# Figure 2: Joint SLO attainment
fig, ax = plt.subplots(figsize=(8, 4.5))

line(ax, formal, "primary_attainment_pct")
ax.axhline(
    95, color="#b45309", linestyle="--",
    label="95% requirement"
)
ax.set_ylim(0, 105)
ax.set_ylabel("Joint SLO attainment (%)")
ax.set_title("Joint TTFT and TPOT SLO compliance")
ax.legend(frameon=False)

save(fig, "02_slo_attainment")

# Figure 3: Latency trade-off
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

line(axes[0], formal, "p95_ttft_ms")
axes[0].axhline(
    500, color="#b45309", linestyle="--"
)
axes[0].set_ylabel("P95 TTFT (ms)")
axes[0].set_title("Time to first token")

line(axes[1], formal, "p95_tpot_ms")
axes[1].axhline(
    25, color="#b45309", linestyle="--"
)
axes[1].set_ylabel("P95 TPOT (ms)")
axes[1].set_title("Time per output token")

save(fig, "03_latency_tradeoff")

# Figure 4: Server-side scheduler behaviour
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

for ax, metric, title, ylabel in [
    (axes[0,0], "running_mean",
     "Running requests", "Mean requests"),
    (axes[0,1], "waiting_mean",
     "Waiting requests", "Mean requests"),
    (axes[1,0], "queue_mean_ms",
     "Server queue duration", "Milliseconds"),
    (axes[1,1], "decode_mean_ms",
     "Server decode duration", "Milliseconds"),
]:
    line(ax, prom, metric)
    ax.set_title(title)
    ax.set_ylabel(ylabel)

save(fig, "04_scheduler_behavior")

# Figure 5: CUDA kernel execution
families = [
    "GEMM/GEMV",
    "FlashAttention",
    "Activation",
    "Normalization",
    "KV cache update",
    "Other Triton",
    "Other",
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
y = np.arange(len(families))

for i, (c, label, color) in enumerate(
    zip(configs, labels, colors)
):
    by_family = {
        r["family"]: r for r in kernels
        if r["config"] == c
    }

    for ax, metric in [
        (axes[0], "total_s"),
        (axes[1], "mean_us"),
    ]:
        ax.barh(
            y + (i-.5)*.36,
            [
                float(by_family[f][metric])
                for f in families
            ],
            height=.36, color=color,
            label=label
        )
        ax.set_yticks(y, families)

axes[0].set_title("Aggregate kernel duration")
axes[0].set_xlabel("Seconds")
axes[1].set_title("Mean kernel duration")
axes[1].set_xlabel("Microseconds")

for ax in axes:
    ax.invert_yaxis()
    ax.legend(frameon=False)

save(fig, "05_cuda_kernel_comparison")

print("ARTICLE2_FIGURES_COMPLETE")
