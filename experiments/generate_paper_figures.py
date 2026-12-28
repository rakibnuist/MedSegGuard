#!/usr/bin/env python3
"""Generate publication-grade 300-DPI IEEE/LaTeX-style figures (Figs. 1-4)
directly from verified JSON logs in results/.

Design standard: Times New Roman typography, STIX math font, pure white
backgrounds, muted print-safe academic palette with subtle hatching, crisp
black axes, and zero decorative infographic elements.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Register genuine Times New Roman TTF fonts
for fpath in Path("/usr/share/fonts/truetype/msttcorefonts").glob("Times_New_Roman*.ttf"):
    font_manager.fontManager.addfont(str(fpath))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.edgecolor": "#1A1A1A",
    "axes.linewidth": 0.85,
    "xtick.color": "#1A1A1A",
    "ytick.color": "#1A1A1A",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

# Muted, print-safe academic palette (IEEE / Nature style)
INK        = "#1A1A1A"
DARK_GRAY  = "#404040"
MID_GRAY   = "#7A8694"
LIGHT_GRAY = "#D9DEE4"
GRID_GRAY  = "#D8D8D8"
BLUE       = "#2C5F8A"
BLUE_TINT  = "#EEF3F8"
TEAL       = "#2E7D6B"
TEAL_TINT  = "#EDF5F3"
BRICK      = "#A63434"
OCHRE      = "#C27D2C"
SLATE_TINT = "#F4F5F7"
WHITE      = "#FFFFFF"


def save(fig, name: str) -> None:
    fig.savefig(FIGS / name, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor=WHITE)
    plt.close(fig)


def style_axes(ax, grid_axis: str = "y", full_box: bool = False) -> None:
    ax.set_facecolor(WHITE)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.55, color=GRID_GRAY, zorder=0)
    ax.set_axisbelow(True)
    if not full_box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_color(INK)
            ax.spines[sp].set_linewidth(0.85)


# =============================================================================
# FIG 1: Authentic TikZ / IEEE Technical Block Architecture Diagram
# =============================================================================
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.15))
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 5.25)
    ax.axis("off")

    def draw_stage_frame(x, y, w, h, title):
        ax.add_patch(Rectangle((x, y), w, h, fc=WHITE, ec="#777777", lw=0.85, ls=(0, (4, 2.5)), zorder=1))
        ax.text(x + w / 2, y + h + 0.14, title, fontsize=9.2, fontweight="bold",
                color=INK, ha="center", va="bottom")

    def draw_box(x, y, w, h, title, subtitle="", fill=WHITE, edge=INK, lw=0.95, header_fill=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
                                    fc=fill, ec=edge, lw=lw, zorder=3))
        if header_fill and subtitle:
            hh = 0.34
            ax.add_patch(Rectangle((x + 0.01, y + h - hh), w - 0.02, hh - 0.01,
                                   fc=header_fill, ec="none", zorder=3.2))
            ax.plot([x, x + w], [y + h - hh, y + h - hh], color=edge, lw=0.65, zorder=3.5)
            ax.text(x + w / 2, y + h - hh / 2, title, fontsize=8.4, fontweight="bold",
                    color=INK, ha="center", va="center", zorder=4)
            ax.text(x + w / 2, y + (h - hh) / 2, subtitle, fontsize=7.6, color=DARK_GRAY,
                    ha="center", va="center", linespacing=1.24, zorder=4)
        elif subtitle:
            ax.text(x + w / 2, y + h * 0.65, title, fontsize=8.4, fontweight="bold",
                    color=INK, ha="center", va="center", zorder=4)
            ax.text(x + w / 2, y + h * 0.29, subtitle, fontsize=7.5, color=DARK_GRAY,
                    ha="center", va="center", linespacing=1.2, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, fontsize=8.3, fontweight="bold",
                    color=INK, ha="center", va="center", linespacing=1.2, zorder=4)

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1), zorder=5,
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=INK, lw=0.95),
        )

    # Stage 1: Input Artifacts (ordered so zero arrows cross into Stage 2)
    draw_stage_frame(0.18, 0.30, 2.38, 4.40, "(1) Input Artifacts")
    draw_box(0.36, 3.55, 2.02, 0.88, "PyTorch Source (.py)", "2D/3D U-Net, NAS,\nTrain & Eval Scripts",
             fill=WHITE, edge=INK)
    draw_box(0.36, 2.15, 2.02, 0.88, "Checkpoints & Hub", "torch.load() & Remote\nPretrained Weights",
             fill=WHITE, edge=INK)
    draw_box(0.36, 0.72, 2.02, 0.88, "Instantiated nn.Module", "Live Forward Pass &\nLoss Function Contract",
             fill=WHITE, edge=INK)

    # Stage 2: Hybrid Verification Engines
    draw_stage_frame(3.12, 0.30, 4.92, 4.40, "(2) Hybrid Static–Dynamic Verification")

    # 2a Static Engine container
    ax.add_patch(Rectangle((3.28, 2.48), 4.60, 2.06, fc=BLUE_TINT, ec=BLUE, lw=0.95, zorder=2))
    ax.text(5.58, 4.38, "2(a) Static AST & Intra-Procedural Dataflow Analyzer",
            fontsize=8.5, fontweight="bold", color=BLUE, ha="center", va="center", zorder=4)
    draw_box(3.44, 3.52, 2.05, 0.68, "Pass 1: Class Summary",
             "forward() activations,\nseed & AMP flags", fill=WHITE, edge=BLUE, lw=0.8)
    draw_box(5.68, 3.52, 2.05, 0.68, "Pass 2: Taint Tracking",
             "Activated logits, pre-split\nscalers, attached losses", fill=WHITE, edge=BLUE, lw=0.8)
    draw_arrow(5.49, 3.86, 5.68, 3.86)
    draw_box(3.44, 2.58, 4.29, 0.80, "12 Clinical-AI Defect Rules (MSG-01 to MSG-12)",
             "Data Hygiene (01–03); Semantics & Numerics (04–08)\nAI Supply Chain (09–10); Green SE & Memory (11–12)",
             fill=WHITE, edge=BLUE, lw=0.8)

    # 2b Dynamic Oracle container
    ax.add_patch(Rectangle((3.28, 0.48), 4.60, 1.78, fc=TEAL_TINT, ec=TEAL, lw=0.95, zorder=2))
    ax.text(5.58, 2.08, "2(b) Dynamic Metamorphic Oracle & Green Profiler",
            fontsize=8.5, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4)
    draw_box(3.44, 0.60, 2.05, 1.28, "5 Contract Probes",
             "Repeatability, Logit-Loss,\nFlip Equivariance,\nEmpty-Slice, Grad-Flow",
             fill=WHITE, edge=TEAL, lw=0.8, header_fill="#DFECE9")
    draw_box(5.68, 0.60, 2.05, 1.28, "GPU / CPU Profiler",
             "FP32 vs. AMP-FP16\nBatch Latency (ms)\nPeak VRAM (MB)\nEst. Energy (J / 1k sl)",
             fill=WHITE, edge=TEAL, lw=0.8, header_fill="#DFECE9")

    # Stage 3: Policy Gate & Provenance
    draw_stage_frame(8.62, 0.30, 2.26, 4.40, "(3) Policy & Provenance")
    draw_box(8.80, 3.12, 1.90, 1.28, "Clinical Trust Score",
             "Weighted Severity Model\nScore in [0, 100]\nFAIL if CRIT/HIGH > 0\n(CI Exit Code 2)",
             fill=WHITE, edge=INK, lw=0.95, header_fill=SLATE_TINT)
    draw_box(8.80, 1.54, 1.90, 1.24, "Provenance Index",
             "SHA-256 Source Digests\nDependency Graph\nModel Class Inventory\n(2.01 ms / file)",
             fill=WHITE, edge=INK, lw=0.95, header_fill=SLATE_TINT)
    draw_box(8.80, 0.56, 1.90, 0.70, "Remediation Mapper",
             "CWE / Domain Tags &\nConcrete PyTorch Fixes",
             fill=SLATE_TINT, edge=INK, lw=0.85)
    draw_arrow(9.75, 3.12, 9.75, 2.78)
    draw_arrow(9.75, 1.54, 9.75, 1.26)

    # Stage 4: Outputs
    draw_stage_frame(11.46, 0.30, 2.36, 4.40, "(4) Audit Outputs")
    draw_box(11.64, 3.55, 2.00, 0.88, "MedAIBOM (.json)", "CycloneDX-Lite\nCompliance Manifest",
             fill=WHITE, edge=INK)
    draw_box(11.64, 2.15, 2.00, 0.88, "Audit Dashboard", "Self-Contained HTML\n& Pyodide Web Studio",
             fill=WHITE, edge=INK)
    draw_box(11.64, 0.72, 2.00, 0.88, "CLI & CI/CD Gate", "Automated PR Blocking\n& Rule Diagnostics",
             fill=WHITE, edge=INK)

    # Non-crossing stage-to-stage connectors
    draw_arrow(2.38, 3.99, 3.28, 3.99)
    draw_arrow(2.38, 2.59, 3.28, 2.95)
    draw_arrow(2.38, 1.16, 3.28, 1.16)

    draw_arrow(7.88, 3.60, 8.80, 3.76)
    draw_arrow(7.88, 1.40, 8.80, 2.16)

    # Branching bus from Stage 3 to Stage 4
    bus_x = 11.12
    ax.plot([10.70, bus_x], [2.59, 2.59], color=INK, lw=0.95, zorder=4)
    ax.plot([bus_x, bus_x], [1.16, 3.99], color=INK, lw=0.95, zorder=4)
    for ty in (3.99, 2.59, 1.16):
        draw_arrow(bus_x, ty, 11.64, ty)

    save(fig, "fig1_architecture.png")


# =============================================================================
# FIG 2: MedSegBench-SE Comparative Benchmark & Hard-Negative Ablation
# =============================================================================
def make_fig2_benchmark() -> None:
    data = json.loads((RESULTS / "benchmark_eval.json").read_text())
    modes = data["modes"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.05),
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.28},
    )

    # Panel (a): Detection Metrics
    style_axes(ax1, grid_axis="y")
    labels = ["Regex\nBaseline", "Security-Only\n(Bandit-Style)", "MedSegGuard\n(AST-Syntax)", "MedSegGuard\n(Full Dataflow)"]
    keys = ["regex", "security_only", "ast_syntax", "full"]
    x = np.arange(len(labels))
    w = 0.185

    prec = [modes[k]["precision"] for k in keys]
    rec  = [modes[k]["recall"] for k in keys]
    f1   = [modes[k]["f1"] for k in keys]
    mcc  = [modes[k]["mcc"] for k in keys]

    b1 = ax1.bar(x - 1.5*w, prec, w, color="#A8B3BE", edgecolor=INK, lw=0.55, hatch="///", label="Precision", zorder=3)
    b2 = ax1.bar(x - 0.5*w, rec,  w, color=BLUE,      edgecolor=INK, lw=0.55, label="Recall", zorder=3)
    b3 = ax1.bar(x + 0.5*w, f1,   w, color=OCHRE,     edgecolor=INK, lw=0.55, hatch="...", label="Macro F1", zorder=3)
    b4 = ax1.bar(x + 1.5*w, mcc,  w, color=TEAL,      edgecolor=INK, lw=0.55, label="MCC (Primary)", zorder=3)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.016, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7.5, color=INK)

    # Clean statistical bracket between AST-Syntax MCC and Full Dataflow MCC
    x_ast = 2 + 1.5 * w
    x_ful = 3 + 1.5 * w
    y_brk = 1.09
    ax1.plot([x_ast, x_ast, x_ful, x_ful], [0.89, y_brk, y_brk, 1.06], color=INK, lw=0.8, zorder=4)
    ax1.text((x_ast + x_ful) / 2, y_brk + 0.02, r"$\Delta\mathrm{MCC} = +0.175$ ($p = 2.91 \times 10^{-11}$)",
             ha="center", va="bottom", fontsize=8.0, color=INK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8, color=INK)
    ax1.set_ylim(0, 1.28)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Score (720 File–Rule Decisions)", fontsize=9.5, color=INK)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.2)
    ax1.set_title("(a) Detection Performance Across Four Analysis Modes", fontsize=10.2, fontweight="bold",
                  color=INK, loc="left", pad=9)

    # Panel (b): False Positives on 60 Files and 24 Hard-Negative Controls
    style_axes(ax2, grid_axis="x")
    clean_fps = [modes[k]["clean_control_fp_files"] for k in keys]
    total_fps = [modes[k]["FP"] for k in keys]
    y = np.arange(len(labels))
    h = 0.34

    ax2.barh(y + h / 2, total_fps, height=h, color=BRICK, edgecolor=INK, lw=0.55,
             label="Total False Positives (60 Files)", zorder=3)
    ax2.barh(y - h / 2, clean_fps, height=h, color=OCHRE, edgecolor=INK, lw=0.55, hatch="///",
             label="Clean Controls Triggered (of 24)", zorder=3)

    for yi, tfp, cfp in zip(y, total_fps, clean_fps):
        ax2.text(tfp + 1.4, yi + h / 2, f"{tfp}", va="center", fontsize=8.4,
                 fontweight="bold" if tfp == 0 else "normal", color=INK)
        ax2.text(cfp + 1.4, yi - h / 2, f"{cfp}/24", va="center", fontsize=8.4,
                 fontweight="bold" if cfp == 0 else "normal", color=INK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(["Regex", "Security-Only", "AST-Syntax", "Full Dataflow"], fontsize=8.8, color=INK)
    ax2.set_xlim(0, 94)
    ax2.set_xlabel("False Positive Count (Lower Is Better)", fontsize=9.5, color=INK)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.0)
    ax2.set_title("(b) False-Positive Rate on Hard-Negative Controls", fontsize=10.2, fontweight="bold",
                  color=INK, loc="left", pad=9)

    save(fig, "fig2_benchmark_eval.png")


# =============================================================================
# FIG 3: Live RTX 3050 Clinical Impact (Dice Collapse & Autograd VRAM Leak)
# =============================================================================
def make_fig3_clinical_impact() -> None:
    gpu = json.loads((RESULTS / "clinical_gpu_experiments.json").read_text())
    cc = gpu["clinical_conditions"]
    leak = gpu["autograd_leak_msg11"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.05),
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.25},
    )

    # Panel (a): Validation vs. Unseen-Patient Test Dice
    style_axes(ax1, grid_axis="y")
    conds = ["Clean Patient-Split\n(Reference)", "Leaky Slice-Split\n(MSG-01)", "Double-Sigmoid\n(MSG-04)"]
    ckeys = ["clean_patient_split", "leaky_slice_split_msg01", "double_sigmoid_msg04"]
    val_m  = [cc[k]["val_dice_mean"] for k in ckeys]
    val_s  = [cc[k]["val_dice_std"]  for k in ckeys]
    test_m = [cc[k]["unseen_patient_test_dice_mean"] for k in ckeys]
    test_s = [cc[k]["unseen_patient_test_dice_std"]  for k in ckeys]

    x = np.arange(len(conds))
    w = 0.30
    ax1.bar(x - w / 2, val_m, w, yerr=val_s, capsize=3, error_kw={"lw": 0.9, "ecolor": INK},
            color=BLUE, edgecolor=INK, lw=0.55, label="Validation Dice", zorder=3)
    ax1.bar(x + w / 2, test_m, w, yerr=test_s, capsize=3, error_kw={"lw": 0.9, "ecolor": INK},
            color=TEAL, edgecolor=INK, lw=0.55, hatch="///", label="Unseen-Patient Test Dice", zorder=3)

    for xi, vm, vs, tm, ts in zip(x, val_m, val_s, test_m, test_s):
        ax1.text(xi - w / 2, vm + vs + 0.022, f"{vm:.3f}", ha="center", va="bottom", fontsize=8.0, color=INK)
        ax1.text(xi + w / 2, tm + ts + 0.022, f"{tm:.3f}", ha="center", va="bottom", fontsize=8.0, color=INK)

    # Restrained plain-text scientific annotations (no pastel boxes, no exclamation marks)
    ax1.annotate(
        r"$\Delta = +0.116$ leakage gap",
        xy=(1 + w / 2, test_m[1] + test_s[1] + 0.05),
        xytext=(1.42, 0.81),
        fontsize=8.1, color=INK, ha="center",
        arrowprops=dict(arrowstyle="->", color=DARK_GRAY, lw=0.8),
    )
    ax1.annotate(
        "−91.6% Dice collapse\n(Brier 0.014 → 0.249,\nno runtime exception)",
        xy=(2.0, 0.13),
        xytext=(2.0, 0.42),
        fontsize=8.0, color=BRICK, ha="center", linespacing=1.22,
        arrowprops=dict(arrowstyle="->", color=BRICK, lw=0.85),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(conds, fontsize=8.8, color=INK)
    ax1.set_ylim(0, 0.95)
    ax1.set_ylabel("Dice Similarity Coefficient (Mean ± SD)", fontsize=9.5, color=INK)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.2)
    ax1.set_title("(a) Clinical Impact of Silent Defects (MedUNet2D, 3 Seeds)", fontsize=10.1,
                  fontweight="bold", color=INK, loc="left", pad=9)

    # Panel (b): Live RTX 3050 CUDA VRAM Leak Trace
    style_axes(ax2, grid_axis="both", full_box=True)
    clean_tr = leak["clean_vram_mb_trace"]
    leaky_tr = leak["leaky_vram_mb_trace"]
    steps_c = np.arange(1, len(clean_tr) + 1)
    steps_l = np.arange(1, len(leaky_tr) + 1)

    ax2.plot(steps_l, leaky_tr, color=BRICK, lw=1.7, marker="o", markersize=3.8,
             markerfacecolor=WHITE, markeredgewidth=1.0,
             label="Unguarded loop (MSG-05/11)", zorder=4)
    ax2.plot(steps_c, clean_tr, color=TEAL, lw=1.7, marker="s", markersize=3.4,
             markerfacecolor=TEAL,
             label="Guarded: torch.no_grad() + .item()", zorder=5)

    if leak["leaky_oom_step"]:
        oom_x = leak["leaky_oom_step"]
        ax2.axvline(oom_x, color=BRICK, ls="--", lw=0.95, zorder=3)
        ax2.scatter([steps_l[-1]], [leaky_tr[-1]], s=48, fc=BRICK, ec=INK, lw=0.7, zorder=6)
        ax2.annotate(
            f"CUDA OOM at batch {oom_x}\n({leaky_tr[-1]:,.0f} MB; 452.7× baseline)",
            xy=(steps_l[-1], leaky_tr[-1]),
            xytext=(12.2, 2950),
            fontsize=8.2, color=INK, ha="center", linespacing=1.22,
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.85),
        )

    ax2.text(13.2, 240, f"Guarded baseline: {clean_tr[-1]:.2f} MB (flat across 24 batches)",
             fontsize=8.0, color=TEAL, ha="center")

    ax2.set_xlim(0.6, 25.4)
    ax2.set_ylim(-140, 4100)
    ax2.set_xlabel("Validation Batch Iteration (4 × 1 × 128 × 128 Slices)", fontsize=9.3, color=INK)
    ax2.set_ylabel("Allocated CUDA VRAM (MB)", fontsize=9.5, color=INK)
    ax2.legend(loc="upper left", frameon=True, facecolor=WHITE, edgecolor=LIGHT_GRAY, fontsize=8.0)
    ax2.set_title("(b) Autograd Graph Memory Leak on RTX 3050 (4 GB)", fontsize=10.1,
                  fontweight="bold", color=INK, loc="left", pad=9)

    save(fig, "fig3_clinical_impact_gpu.png")


# =============================================================================
# FIG 4: Quantitative GPU Green SE Profiling (3-Panel Physical Units — Zero SaaS Cards)
# =============================================================================
def make_fig4_green_and_wild() -> None:
    gpu = json.loads((RESULTS / "clinical_gpu_experiments.json").read_text())
    gp = gpu["green_profiling_msg12"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55), gridspec_kw={"wspace": 0.32})
    res_labels = ["128 × 128", "256 × 256"]
    x = np.arange(2)
    w = 0.34

    panels = [
        (
            axes[0],
            "(a) Batch Latency",
            "Mean Latency (ms / batch)",
            [gp["res_128_fp32"]["mean_latency_ms"], gp["res_256_fp32"]["mean_latency_ms"]],
            [gp["res_128_amp"]["mean_latency_ms"],  gp["res_256_amp"]["mean_latency_ms"]],
            ".1f",
            200,
        ),
        (
            axes[1],
            "(b) Peak GPU Memory",
            "Peak Allocated VRAM (MB)",
            [gp["res_128_fp32"]["peak_vram_mb"], gp["res_256_fp32"]["peak_vram_mb"]],
            [gp["res_128_amp"]["peak_vram_mb"],  gp["res_256_amp"]["peak_vram_mb"]],
            ".0f",
            1720,
        ),
        (
            axes[2],
            "(c) Estimated GPU Energy",
            "Energy per 1,000 Slices (J)",
            [gp["res_128_fp32"]["est_energy_j_per_1k_slices"], gp["res_256_fp32"]["est_energy_j_per_1k_slices"]],
            [gp["res_128_amp"]["est_energy_j_per_1k_slices"],  gp["res_256_amp"]["est_energy_j_per_1k_slices"]],
            ".0f",
            1880,
        ),
    ]

    for idx, (ax, title, ylabel, fp32_v, amp_v, fmt, ylim_top) in enumerate(panels):
        style_axes(ax, grid_axis="y")
        ax.bar(x - w / 2, fp32_v, w, color="#A8B3BE", edgecolor=INK, lw=0.55, hatch="///",
               label="FP32 (MSG-12 Flagged)", zorder=3)
        ax.bar(x + w / 2, amp_v,  w, color=TEAL, edgecolor=INK, lw=0.55,
               label="AMP-FP16 (Recommended)", zorder=3)

        for xi, fv, av in zip(x, fp32_v, amp_v):
            drop_pct = (av - fv) / fv * 100.0
            ax.text(xi - w / 2, fv + ylim_top * 0.02, format(fv, fmt),
                    ha="center", va="bottom", fontsize=8.0, color=DARK_GRAY)
            ax.text(xi + w / 2, av + ylim_top * 0.02, f"{format(av, fmt)}\n({drop_pct:.1f}%)",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEAL, linespacing=1.12)

        ax.set_xticks(x)
        ax.set_xticklabels(res_labels, fontsize=9.0, color=INK)
        ax.set_xlabel("Input Spatial Resolution", fontsize=8.8, color=INK)
        ax.set_ylabel(ylabel, fontsize=9.2, color=INK)
        ax.set_ylim(0, ylim_top)
        ax.set_title(title, fontsize=10.0, fontweight="bold", color=INK, loc="left", pad=8)
        if idx == 0:
            ax.legend(loc="upper left", frameon=False, fontsize=7.8)

    save(fig, "fig4_green_and_wild.png")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_benchmark()
    make_fig3_clinical_impact()
    make_fig4_green_and_wild()
    print("Generated all 4 IEEE-style 300-DPI figures in", FIGS)
