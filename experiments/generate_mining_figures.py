#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for the MedSegMine-50
Real-World GitHub Mining Study (Figs. 5 & 6).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFCFF",
})

NAVY = "#0F172A"
TEAL = "#0D9488"
INDIGO = "#2563EB"
CRIMSON = "#C81E3A"
AMBER = "#D97706"
EMERALD = "#059669"
SLATE = "#475569"

SEV_COLORS = {"CRITICAL": CRIMSON, "HIGH": AMBER, "MEDIUM": INDIGO, "LOW": TEAL}


def fig5_prevalence_and_temporal(s11: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.30, 1.05], "wspace": 0.28})

    # Panel A: Repository-Level Prevalence (%) across all 12 rules (v1.1)
    by_rule = s11["by_rule"]
    rids = sorted(by_rule.keys(), key=lambda r: (by_rule[r]["repos_affected_pct"], by_rule[r]["total_instances"]))
    pcts = [by_rule[r]["repos_affected_pct"] for r in rids]
    insts = [by_rule[r]["total_instances"] for r in rids]
    cols = [SEV_COLORS[by_rule[r]["severity"]] for r in rids]
    short_names = {
        "MSG-01": "MSG-01 · Slice Split Leakage",
        "MSG-02": "MSG-02 · Pre-Split Norm Leak",
        "MSG-03": "MSG-03 · Val Loader Shuffle",
        "MSG-04": "MSG-04 · Double-Sigmoid Loss",
        "MSG-05": "MSG-05 · Missing eval/no_grad",
        "MSG-06": "MSG-06 · Unsmoothed Dice/IoU",
        "MSG-07": "MSG-07 · Bilinear Mask Resize",
        "MSG-08": "MSG-08 · Missing Seed Pinning",
        "MSG-09": "MSG-09 · Unsafe torch.load (RCE)",
        "MSG-10": "MSG-10 · Unpinned Remote Hub",
        "MSG-11": "MSG-11 · Autograd Loss Leak",
        "MSG-12": "MSG-12 · FP32-Only CUDA (No AMP)",
    }
    labels = [short_names[r] for r in rids]
    y = np.arange(len(rids))

    bars = ax1.barh(y, pcts, color=cols, height=0.66, edgecolor="white", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("% of 50 Flagship Medical Segmentation Repositories Affected", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title("A. Prevalence Across MedSegMine-50 (988K LOC, v1.1)", fontsize=10.2, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b, pct, cnt in zip(bars, pcts, insts):
        txt = f"{pct:.0f}% ({cnt})" if cnt > 0 else "0%"
        ax1.text(b.get_width() + 1.4, b.get_y() + b.get_height() / 2, txt,
                 va="center", fontsize=8.0, fontweight="bold", color=NAVY)

    handles = [plt.Rectangle((0, 0), 1, 1, color=SEV_COLORS[s], label=s) for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW")]
    ax1.legend(handles=handles, title="Severity", fontsize=7.8, title_fontsize=8.0, loc="lower right", frameon=True)

    # Panel B: Temporal Shift — Legacy Era (<=2022, n=34) vs. Foundation Era (2023–2026, n=16)
    temp = s11["statistical_tests"]["temporal_legacy_vs_modern"]
    t_rules = ["MSG-09", "MSG-12", "MSG-11", "MSG-10", "MSG-01"]
    t_lbls = ["MSG-09\nUnsafe\nLoad", "MSG-12\nFP32\nOnly", "MSG-11\nAutograd\nLeak", "MSG-10\nUnpinned\nHub", "MSG-01\nSlice\nLeak"]
    leg_vals = [temp[r]["legacy_pct"] for r in t_rules]
    mod_vals = [temp[r]["modern_pct"] for r in t_rules]

    x = np.arange(len(t_rules))
    w = 0.35
    b1 = ax2.bar(x - w / 2, leg_vals, w, label="Legacy Era (≤2022, n=34)", color="#64748B", edgecolor="white")
    b2 = ax2.bar(x + w / 2, mod_vals, w, label="Foundation Era (2023–26, n=16)", color=INDIGO, edgecolor="white")

    ax2.set_xticks(x)
    ax2.set_xticklabels(t_lbls, fontsize=8.0, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("% of Repositories Affected", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("B. Legacy vs. Foundation-Model Era (SAM / Mamba)", fontsize=10.2, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.0, loc="upper right", frameon=True)

    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)

    ax2.text(
        0.97, 0.77,
        "Key Temporal Finding:\nCWE-502 persists at 93.8%\nin 2023–26 repos; unpinned\nHF/Hub loads jumped 6.5×\n(2.9% → 18.8%, p = 0.091).",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.8, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF3C7", edgecolor=AMBER, lw=1.0),
    )

    out = FIGS / "fig5_github_mining_prevalence.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def fig6_hardening_and_stars(s10: dict, s11: dict, a10: dict, a11: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24})

    # Panel A: Manual Wild Precision Audit — v1.0 vs v1.1 across all 10 active rules + Overall
    rids = sorted(a11["per_rule_precision"].keys())
    p10 = [a10["per_rule_precision"][r]["precision"] * 100 for r in rids] + [a10["overall_precision"] * 100]
    p11 = [a11["per_rule_precision"][r]["precision"] * 100 for r in rids] + [a11["overall_precision"] * 100]
    lbls = rids + ["OVERALL\n(N=80)"]

    x = np.arange(len(lbls))
    w = 0.37
    ax1.bar(x - w / 2, p10, w, label=f"v1.0 ({a10['overall_precision']*100:.1f}% P)", color="#94A3B8", edgecolor="white")
    bars11 = ax1.bar(x + w / 2, p11, w, label=f"v1.1 ({a11['overall_precision']*100:.1f}% P)", color=TEAL, edgecolor="white")
    bars11[-1].set_color(EMERALD)

    ax1.axvline(len(rids) - 0.5, color="#CBD5E1", linestyle="--", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.8, fontweight="bold", color=NAVY, rotation=24, ha="right")
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Manually Audited Wild Precision (%)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax1.set_title("A. Empirical Hardening Loop: v1.0 → v1.1 Wild Precision (N=80)", fontsize=10.2, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.9, loc="upper left", frameon=True)

    for idx, (v0, v1) in enumerate(zip(p10, p11)):
        ax1.text(x[idx] + w / 2, v1 + 2.0, f"{v1:.0f}%", ha="center", va="bottom",
                 fontsize=7.4, fontweight="bold", color=EMERALD if idx == len(lbls) - 1 else NAVY)

    gain = a11["comparison_vs_v1_0"]["precision_gain_pp"]
    pf = a11["comparison_vs_v1_0"]["fisher_exact_p"]
    ax1.text(
        0.98, 0.97,
        f"+{gain:.1f} pp Precision (p = {pf:.4f})\n−31.0% Alerts (846 → 584) · 0 Bench Regression",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor=EMERALD, lw=1.0),
    )

    # Panel B: GitHub Stars (log) vs. Defect Density (findings/kLOC) across 50 Flagship Repos
    repos = s11["repositories"]
    stars = np.array([r["stars"] for r in repos], dtype=float)
    dens = np.array([r["findings_per_kloc"] for r in repos], dtype=float)
    crit = np.array([r["critical"] for r in repos], dtype=float)
    colors_sc = [CRIMSON if c >= 10 else (AMBER if c >= 1 else EMERALD) for c in crit]
    sizes_sc = np.clip(np.sqrt(np.array([r["total_loc"] for r in repos])) * 0.9 + 26, 30, 260)

    ax2.scatter(stars, dens, s=sizes_sc, c=colors_sc, alpha=0.82, edgecolors="white", linewidth=0.9)
    ax2.set_xscale("log")
    ax2.set_xlabel("GitHub Stars (Log Scale · Popularity)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Defect Density (Findings / kLOC)", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.set_title("B. Popularity Does Not Guarantee Clinical Hygiene (n=50)", fontsize=10.2, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(True, which="both", linestyle="--", alpha=0.28)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylim(-0.6, max(dens) * 1.18)

    highlights = {
        "MIC-DKFZ/nnUNet": ("nnUNet", (-8, 16)),
        "Project-MONAI/MONAI": ("MONAI", (-46, 12)),
        "JunMa11/SegLossOdyssey": ("SegLossOdyssey (0)", (-72, 16)),
        "wasserth/TotalSegmentator": ("TotalSegmentator", (-48, -16)),
        "HiLab-git/SSL4MIS": ("SSL4MIS", (10, 2)),
        "Beckschen/TransUNet": ("TransUNet", (-18, 12)),
        "Project-MONAI/research-contributions": ("MONAI-Research", (8, 8)),
        "ENHANCE-PET/MOOSE": ("MOOSE (0)", (8, 12)),
        "BAAI-DCAI/SegVol": ("SegVol", (8, 4)),
    }
    for r in repos:
        if r["full_name"] in highlights:
            lbl, offset = highlights[r["full_name"]]
            ax2.annotate(
                lbl, (r["stars"], r["findings_per_kloc"]),
                xytext=offset, textcoords="offset points",
                fontsize=7.3, fontweight="bold", color=NAVY,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
            )

    st = s11["statistical_tests"]["spearman_stars_vs_density"]
    ax2.text(
        0.97, 0.97,
        f"Spearman ρ = {st['rho']:.3f} (p = {st['p']:.2f}, n.s.)\nRed: ≥10 CRITICAL · Amber: 1–9 · Green: 0",
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.6, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
    )

    out = FIGS / "fig6_mining_hardening_and_stats.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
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
