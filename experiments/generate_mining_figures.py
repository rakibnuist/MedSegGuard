#!/usr/bin/env python3
"""Generate publication-grade 300-DPI IEEE/LaTeX-style figures for the
MedSegMine-50 Real-World GitHub Mining Study (Figs. 5 & 6).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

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

INK       = "#1A1A1A"
DARK_GRAY = "#404040"
GRID_GRAY = "#D8D8D8"
BLUE      = "#2C5F8A"
TEAL      = "#2E7D6B"
BRICK     = "#A63434"
OCHRE     = "#C27D2C"
SLATE     = "#9AA5B1"
WHITE     = "#FFFFFF"

SEV_COLORS = {"CRITICAL": BRICK, "HIGH": OCHRE, "MEDIUM": BLUE, "LOW": TEAL}
SEV_HATCH  = {"CRITICAL": "", "HIGH": "///", "MEDIUM": "", "LOW": "..."}


def fig5_prevalence_and_temporal(s11: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.45),
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.28},
    )

    # Panel (a): Repository-Level Prevalence (%) across all 12 rules (v1.1)
    by_rule = s11["by_rule"]
    rids = sorted(by_rule.keys(), key=lambda r: (by_rule[r]["repos_affected_pct"], by_rule[r]["total_instances"]))
    pcts = [by_rule[r]["repos_affected_pct"] for r in rids]
    insts = [by_rule[r]["total_instances"] for r in rids]
    sevs = [by_rule[r]["severity"] for r in rids]

    short_names = {
        "MSG-01": "MSG-01: Slice Split Leakage",
        "MSG-02": "MSG-02: Pre-Split Norm Leak",
        "MSG-03": "MSG-03: Val Loader Shuffle",
        "MSG-04": "MSG-04: Double-Sigmoid Loss",
        "MSG-05": "MSG-05: Missing eval/no_grad",
        "MSG-06": "MSG-06: Unsmoothed Dice/IoU",
        "MSG-07": "MSG-07: Bilinear Mask Resize",
        "MSG-08": "MSG-08: Missing Seed Pinning",
        "MSG-09": "MSG-09: Unsafe torch.load (RCE)",
        "MSG-10": "MSG-10: Unpinned Remote Hub",
        "MSG-11": "MSG-11: Autograd Loss Leak",
        "MSG-12": "MSG-12: FP32-Only CUDA",
    }
    labels = [short_names[r] for r in rids]
    y = np.arange(len(rids))

    for yi, pct, cnt, sev in zip(y, pcts, insts, sevs):
        ax1.barh(
            yi, pct, height=0.64,
            color=SEV_COLORS[sev], edgecolor=INK, linewidth=0.55,
            hatch=SEV_HATCH[sev], zorder=3,
        )
        txt = f"{pct:.0f}% ({cnt})" if cnt > 0 else "0%"
        ax1.text(pct + 1.5, yi, txt, va="center", fontsize=8.0, color=INK)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4, color=INK)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Repositories Affected (%, n = 50)", fontsize=9.3, color=INK)
    ax1.set_title("(a) Defect Prevalence Across MedSegMine-50 (v1.1)", fontsize=10.1,
                  fontweight="bold", color=INK, loc="left", pad=9)
    ax1.grid(axis="x", linestyle="--", linewidth=0.55, color=GRID_GRAY, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    handles = [
        Patch(facecolor=SEV_COLORS[s], edgecolor=INK, linewidth=0.55, hatch=SEV_HATCH[s], label=s)
        for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
    ]
    ax1.legend(handles=handles, title="Severity", fontsize=7.9, title_fontsize=8.2,
               loc="lower right", frameon=True, facecolor=WHITE, edgecolor="#CCCCCC")

    # Panel (b): Temporal Comparison — Legacy Era (<=2022, n=34) vs. Foundation Era (2023-26, n=16)
    temp = s11["statistical_tests"]["temporal_legacy_vs_modern"]
    t_rules = ["MSG-09", "MSG-12", "MSG-11", "MSG-10", "MSG-01"]
    t_lbls = ["MSG-09\nUnsafe\nLoad", "MSG-12\nFP32\nOnly", "MSG-11\nAutograd\nLeak",
              "MSG-10\nUnpinned\nHub", "MSG-01\nSlice\nLeak"]
    leg_vals = [temp[r]["legacy_pct"] for r in t_rules]
    mod_vals = [temp[r]["modern_pct"] for r in t_rules]

    x = np.arange(len(t_rules))
    w = 0.34
    b1 = ax2.bar(x - w / 2, leg_vals, w, color=SLATE, edgecolor=INK, lw=0.55, hatch="///",
                 label=r"Legacy ($\leq$2022, $n=34$)", zorder=3)
    b2 = ax2.bar(x + w / 2, mod_vals, w, color=BLUE, edgecolor=INK, lw=0.55,
                 label=r"Foundation Era (2023–26, $n=16$)", zorder=3)

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%",
                 ha="center", va="bottom", fontsize=7.8, color=INK)

    # Clean annotation pointing to MSG-10 temporal shift
    ax2.annotate(
        "MSG-10: 2.9% → 18.8%\n(6.5×, Fisher p = 0.091)",
        xy=(3 + w / 2, 24.5), xytext=(3.15, 62),
        fontsize=8.0, color=INK, ha="center", linespacing=1.2,
        arrowprops=dict(arrowstyle="->", color=DARK_GRAY, lw=0.8),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(t_lbls, fontsize=8.3, color=INK)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("Repositories Affected (%)", fontsize=9.3, color=INK)
    ax2.set_title("(b) Legacy vs. Foundation-Model Repositories", fontsize=10.1,
                  fontweight="bold", color=INK, loc="left", pad=9)
    ax2.grid(axis="y", linestyle="--", linewidth=0.55, color=GRID_GRAY, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.0, loc="upper right", frameon=False)

    out = FIGS / "fig5_github_mining_prevalence.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor=WHITE)
    plt.close(fig)
    print(f"Saved -> {out}")


def fig6_hardening_and_stars(s10: dict, s11: dict, a10: dict, a11: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.45),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.25},
    )

    # Panel (a): Manual Wild Precision Audit (v1.0 vs. v1.1)
    rids = sorted(a11["per_rule_precision"].keys())
    p10 = [a10["per_rule_precision"][r]["precision"] * 100 for r in rids] + [a10["overall_precision"] * 100]
    p11 = [a11["per_rule_precision"][r]["precision"] * 100 for r in rids] + [a11["overall_precision"] * 100]
    lbls = rids + ["Overall\n(N=80)"]

    x = np.arange(len(lbls))
    w = 0.36
    ax1.bar(x - w / 2, p10, w, color=SLATE, edgecolor=INK, lw=0.55, hatch="///",
            label=f"v1.0 ({a10['overall_precision']*100:.1f}% precision)", zorder=3)
    bars11 = ax1.bar(x + w / 2, p11, w, color=TEAL, edgecolor=INK, lw=0.55,
                     label=f"v1.1 ({a11['overall_precision']*100:.1f}% precision)", zorder=3)
    bars11[-1].set_facecolor(BLUE)

    ax1.plot([len(rids) - 0.5, len(rids) - 0.5], [0, 106], color="#888888", linestyle="--", linewidth=0.85, zorder=2)
    for idx, (v0, v1) in enumerate(zip(p10, p11)):
        ax1.text(x[idx] + w / 2, v1 + 2.0, f"{v1:.0f}%", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold" if idx == len(lbls) - 1 else "normal", color=INK)

    gain = a11["comparison_vs_v1_0"]["precision_gain_pp"]
    pf = a11["comparison_vs_v1_0"]["fisher_exact_p"]
    ax1.text(
        0.99, 0.97,
        f"Overall gain: +{gain:.1f} pp (Fisher exact p = {pf:.5f})\nCorpus alerts: 846 → 584 (−31.0%)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.9, color=INK, linespacing=1.25,
        bbox=dict(facecolor=WHITE, edgecolor="none", pad=1.5),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.0, color=INK, rotation=26, ha="right")
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Audited Wild Precision (%)", fontsize=9.3, color=INK)
    ax1.set_title("(a) Wild Precision Before and After Hardening (v1.0 → v1.1)", fontsize=10.0,
                  fontweight="bold", color=INK, loc="left", pad=9)
    ax1.grid(axis="y", linestyle="--", linewidth=0.55, color=GRID_GRAY, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.0, loc="upper left", frameon=False)

    # Panel (b): Repository Popularity (GitHub Stars) vs. Defect Density
    repos = s11["repositories"]
    stars = np.array([r["stars"] for r in repos], dtype=float)
    dens = np.array([r["findings_per_kloc"] for r in repos], dtype=float)
    crit = np.array([r["critical"] for r in repos], dtype=float)
    loc_arr = np.array([r["total_loc"] for r in repos], dtype=float)
    sizes_sc = np.clip(np.sqrt(loc_arr) * 0.72 + 20, 24, 185)

    # Plot three clear groups for clean legend + distinct markers
    masks = [
        (crit >= 10, BRICK, "o", "≥10 CRITICAL findings"),
        ((crit >= 1) & (crit < 10), OCHRE, "s", "1–9 CRITICAL findings"),
        (crit == 0, TEAL, "^", "0 CRITICAL findings"),
    ]
    for mask, col, mk, lbl in masks:
        ax2.scatter(
            stars[mask], dens[mask], s=sizes_sc[mask], c=col, marker=mk,
            alpha=0.82, edgecolors=INK, linewidths=0.55, label=lbl, zorder=4,
        )

    ax2.set_xscale("log")
    ax2.set_xlabel("GitHub Stars (Log Scale)", fontsize=9.3, color=INK)
    ax2.set_ylabel("Defect Density (Findings / kLOC)", fontsize=9.3, color=INK)
    ax2.set_title("(b) Repository Popularity vs. Defect Density (n = 50)", fontsize=10.0,
                  fontweight="bold", color=INK, loc="left", pad=9)
    ax2.grid(True, which="major", linestyle="--", linewidth=0.55, color=GRID_GRAY, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_xlim(250, 14500)
    ax2.set_ylim(-0.7, 11.4)

    # Non-overlapping curated repository callouts (verified open coordinates)
    highlights = {
        "MIC-DKFZ/nnUNet": ("nnUNet", (8600, 2.35)),
        "Project-MONAI/MONAI": ("MONAI", (6400, 1.45)),
        "wasserth/TotalSegmentator": ("TotalSegmentator", (2400, -0.42)),
        "JunMa11/SegLossOdyssey": ("SegLossOdyssey", (5200, 0.65)),
        "HiLab-git/SSL4MIS": ("SSL4MIS", (4450, 3.25)),
        "Beckschen/TransUNet": ("TransUNet", (3550, 4.45)),
        "Project-MONAI/research-contributions": ("MONAI-Research", (1500, 3.75)),
        "BAAI-DCAI/SegVol": ("SegVol", (580, 6.25)),
    }
    for r in repos:
        if r["full_name"] in highlights:
            lbl, (tx, ty) = highlights[r["full_name"]]
            ax2.annotate(
                lbl,
                xy=(r["stars"], r["findings_per_kloc"]),
                xytext=(tx, ty),
                fontsize=7.6, color=INK, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65, shrinkA=1, shrinkB=3),
                zorder=6,
            )

    st = s11["statistical_tests"]["spearman_stars_vs_density"]
    ax2.text(
        0.97, 0.96,
        rf"Spearman $\rho = {st['rho']:.3f}$ ($p = {st['p']:.3f}$, n.s.)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.2, color=INK,
    )
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), frameon=True,
               facecolor=WHITE, edgecolor="#CCCCCC", fontsize=7.5, markerscale=0.72)

    out = FIGS / "fig6_mining_hardening_and_stats.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor=WHITE)
    plt.close(fig)
    print(f"Saved -> {out}")


def main() -> None:
    s10 = json.loads((RESULTS / "github_mining_study_v1_0.json").read_text())
    s11 = json.loads((RESULTS / "github_mining_study_v1_1.json").read_text())
    a10 = json.loads((RESULTS / "wild_fp_audit_labeled_v1_0.json").read_text())
    a11 = json.loads((RESULTS / "wild_fp_audit_labeled_v1_1.json").read_text())
    fig5_prevalence_and_temporal(s11)
    fig6_hardening_and_stars(s10, s11, a10, a11)


if __name__ == "__main__":
    main()
