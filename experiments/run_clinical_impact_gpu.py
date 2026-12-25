#!/usr/bin/env python3
"""Experiment 2: Live CUDA GPU Clinical Impact & Green Efficiency Study +
Experiment 3: Read-Only Real-World Codebase Audit + Sample MedAIBOM Generation.

Trains real 2D PyTorch Medical Segmentation U-Nets across 3 seeds on a controlled
multi-patient lesion phantom benchmark (48 patients x 12 slices = 576 slices,
including 20% lesion-free negative slices) to quantify the real clinical damage of:
  - MSG-01: Patient-Level Slice Split Leakage (inflated Val Dice vs. Unseen Patient Test Dice)
  - MSG-04: Double-Sigmoid Logit-Loss Mismatch (Dice collapse)
  - MSG-06: Unsmoothed Dice NaN rate on empty clinical slices
  - MSG-11: Autograd Graph Memory Leak (peak CUDA VRAM explosion)
  - MSG-12: FP32 vs. AMP-FP16 Green Efficiency (latency, throughput, VRAM, energy)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medsegguard import analyze_directory, generate_med_aibom, render_html_report
from medsegguard.dynamic_oracle import run_metamorphic_oracle, profile_green_efficiency

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Compact 2D Clinical U-Net (~1.9M parameters)
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MedUNet2D(nn.Module):
    def __init__(self, base: int = 32, buggy_sigmoid: bool = False):
        super().__init__()
        self.buggy_sigmoid = buggy_sigmoid
        self.e1 = ConvBlock(1, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.bot = ConvBlock(base * 4, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = ConvBlock(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        b = self.bot(self.pool(s3))
        x = self.d3(torch.cat([self.u3(b), s3], dim=1))
        x = self.d2(torch.cat([self.u2(x), s2], dim=1))
        x = self.d1(torch.cat([self.u1(x), s1], dim=1))
        out = self.head(x)
        return torch.sigmoid(out) if self.buggy_sigmoid else out


# ---------------------------------------------------------------------------
# Multi-Patient 2D Clinical Lesion Phantom Dataset (48 Patients x 12 Slices)
# ---------------------------------------------------------------------------
def build_multi_patient_phantom(n_patients: int = 48, slices_per_pt: int = 12, size: int = 96, seed: int = 2026):
    """Generate realistic multi-patient medical volumes where adjacent slices of the
    same patient share correlated organ geometry, background contrast, and lesion
    location/polarity — modeling real 3D MRI/CT slice correlation!
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    imgs, masks, pids = [], [], []

    for pid in range(n_patients):
        # Patient-specific anatomy & imaging scanner signature (different across patients!)
        organ_cx = rng.uniform(0.42, 0.58) * size
        organ_cy = rng.uniform(0.42, 0.58) * size
        organ_rx = rng.uniform(0.28, 0.36) * size
        organ_ry = rng.uniform(0.26, 0.35) * size
        bg_level = rng.uniform(0.15, 0.35)
        organ_level = rng.uniform(0.42, 0.62)
        # Patient-specific lesion position, contrast & subtle distractor artifact
        les_cx = organ_cx + rng.uniform(-0.14, 0.14) * size
        les_cy = organ_cy + rng.uniform(-0.14, 0.14) * size
        les_r_base = rng.uniform(0.08, 0.14) * size
        # Some patients have bright lesions (+), others slightly dimmer/subtle texture
        les_delta = rng.uniform(0.18, 0.32) if (pid % 3 != 0) else rng.uniform(0.10, 0.18)
        # Patient-specific non-lesion anatomical landmark (distractor blob!)
        dist_cx = organ_cx + rng.uniform(-0.16, 0.16) * size
        dist_cy = organ_cy + rng.uniform(-0.16, 0.16) * size
        dist_r  = rng.uniform(0.06, 0.10) * size
        dist_delta = rng.uniform(0.12, 0.24)

        for s in range(slices_per_pt):
            # Smooth through-plane variation across patient slices
            z_off = (s - slices_per_pt / 2.0) / slices_per_pt
            organ = (((xx - organ_cx) / (organ_rx * (1.0 - 0.12 * abs(z_off)))) ** 2 +
                     ((yy - organ_cy) / (organ_ry * (1.0 - 0.12 * abs(z_off)))) ** 2) <= 1.0
            img = np.full((size, size), bg_level, dtype=np.float32)
            img[organ] = organ_level

            # Add patient-specific anatomical distractor
            dist_mask = ((xx - dist_cx) ** 2 + (yy - dist_cy) ** 2) <= (dist_r ** 2)
            img[dist_mask & organ] += dist_delta

            # 20% slices are lesion-free negative slices (slices 0 and 11)
            mask = np.zeros((size, size), dtype=np.float32)
            if 1 <= s <= slices_per_pt - 2:
                r_s = les_r_base * (1.0 - 0.20 * abs(z_off))
                cx_s = les_cx + rng.normal(0, 0.8)
                cy_s = les_cy + rng.normal(0, 0.8)
                les = ((xx - cx_s) ** 2 + (yy - cy_s) ** 2) <= (r_s ** 2)
                mask[les & organ] = 1.0
                img[les & organ] += les_delta

            # Clinical Gaussian acquisition noise
            img += rng.normal(0.0, 0.12, size=(size, size)).astype(np.float32)
            imgs.append(img[None, :, :])
            masks.append(mask[None, :, :])
            pids.append(pid)

    return (
        torch.from_numpy(np.stack(imgs)),
        torch.from_numpy(np.stack(masks)),
        np.array(pids),
    )


def eval_dice(model: nn.Module, loader: DataLoader, dev: torch.device,
              apply_sigmoid: bool = True, smooth: float = 1e-6) -> Tuple[float, float, float]:
    """Evaluate Dice using standard logit-expecting inference (torch.sigmoid(out) > 0.5)
    plus Brier calibration error — matching what happens when a double-sigmoid model is
    deployed in a standard BCEWithLogitsLoss pipeline!
    """
    model.eval()
    dices = []
    briers = []
    nan_count = 0
    total_slices = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            probs = torch.sigmoid(out) if apply_sigmoid else out
            briers.append(float(((probs - y) ** 2).mean().item()))
            pred = (probs > 0.5).float()
            for i in range(pred.size(0)):
                total_slices += 1
                p_i, t_i = pred[i], y[i]
                inter = (p_i * t_i).sum().item()
                denom = p_i.sum().item() + t_i.sum().item()
                if smooth == 0.0:
                    if denom == 0.0:
                        nan_count += 1
                    else:
                        dices.append(2.0 * inter / denom)
                else:
                    dices.append((2.0 * inter + smooth) / (denom + smooth))
    return float(np.mean(dices)) if dices else 0.0, (nan_count / max(1, total_slices)), float(np.mean(briers))


def train_condition(
    X_tr, y_tr, X_va, y_va, X_te, y_te,
    seed: int, buggy_sigmoid: bool = False, use_amp: bool = True, epochs: int = 18
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True)
    va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=16, shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=16, shuffle=False)

    model = MedUNet2D(base=32, buggy_sigmoid=buggy_sigmoid).to(dev)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and dev.type == "cuda"))

    for _ in range(epochs):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=(use_amp and dev.type == "cuda")):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    # Standard pipeline expects logits -> applies torch.sigmoid(model(x)) at inference!
    val_dice, _, val_brier = eval_dice(model, va_loader, dev, apply_sigmoid=True, smooth=1e-6)
    test_dice, _, test_brier = eval_dice(model, te_loader, dev, apply_sigmoid=True, smooth=1e-6)
    _, unsmoothed_nan_rate, _ = eval_dice(model, te_loader, dev, apply_sigmoid=True, smooth=0.0)
    return {
        "val_dice": round(val_dice, 4),
        "unseen_patient_test_dice": round(test_dice, 4),
        "val_minus_test_gap": round(val_dice - test_dice, 4),
        "test_brier": round(test_brier, 4),
        "unsmoothed_nan_rate": round(unsmoothed_nan_rate, 4),
    }


def measure_autograd_memory_leak(steps: int = 20) -> dict:
    """Measure live CUDA VRAM accumulation for MSG-05 + MSG-11: evaluating validation
    batches without torch.no_grad() and accumulating `val_loss += loss` vs. `loss.item()`.
    Safely captures OOM if VRAM saturates!
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(4, 1, 128, 128, device=dev)
    y = (torch.rand(4, 1, 128, 128, device=dev) > 0.8).float()
    crit = nn.BCEWithLogitsLoss()

    def _run(leaky: bool) -> Tuple[list[float], int | None]:
        model = MedUNet2D(base=32).to(dev)
        if not leaky:
            model.eval()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        total = 0.0
        vram_trace = []
        oom_step = None
        for step_idx in range(1, steps + 1):
            try:
                if leaky:
                    loss = crit(model(x), y)
                    total = total + loss
                else:
                    with torch.no_grad():
                        loss = crit(model(x), y)
                    total = total + loss.item()
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                    vram_trace.append(round(torch.cuda.memory_allocated() / (1024 ** 2), 2))
                else:
                    vram_trace.append(0.0)
            except torch.OutOfMemoryError:
                oom_step = step_idx
                break
        del total, model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return vram_trace, oom_step

    clean_trace, _ = _run(leaky=False)
    leaky_trace, oom_step = _run(leaky=True)
    return {
        "steps_planned": steps,
        "clean_vram_mb_trace": clean_trace,
        "leaky_vram_mb_trace": leaky_trace,
        "clean_final_mb": clean_trace[-1] if clean_trace else 0.0,
        "leaky_peak_mb": max(leaky_trace) if leaky_trace else 0.0,
        "leaky_oom_step": oom_step,
        "vram_inflation_ratio": round((max(leaky_trace) / max(1e-6, clean_trace[-1])), 2) if (clean_trace and leaky_trace) else 1.0,
    }


def run_all_gpu_experiments():
    imgs, masks, pids = build_multi_patient_phantom(n_patients=48, slices_per_pt=12, size=96, seed=2026)

    # Strictly hold out 12 unseen test patients (patients 36..47) for true clinical evaluation!
    te_mask = pids >= 36
    X_te, y_te = imgs[te_mask], masks[te_mask]
    dev_pool_mask = pids < 36
    X_pool, y_pool, p_pool = imgs[dev_pool_mask], masks[dev_pool_mask], pids[dev_pool_mask]

    seeds = [42, 1024, 2026]
    clean_runs, leaky_runs, dsig_runs = [], [], []

    for sd in seeds:
        # 1. Clean Patient-Grouped Split (28 train patients, 8 val patients)
        rng = np.random.default_rng(sd)
        dev_pts = np.arange(36)
        rng.shuffle(dev_pts)
        val_pts = set(dev_pts[:8].tolist())
        va_m = np.array([p in val_pts for p in p_pool])
        X_tr_c, y_tr_c = X_pool[~va_m], y_pool[~va_m]
        X_va_c, y_va_c = X_pool[va_m], y_pool[va_m]

        clean_runs.append(train_condition(X_tr_c, y_tr_c, X_va_c, y_va_c, X_te, y_te, seed=sd, buggy_sigmoid=False))
        dsig_runs.append(train_condition(X_tr_c, y_tr_c, X_va_c, y_va_c, X_te, y_te, seed=sd, buggy_sigmoid=True))

        # 2. Leaky Random Slice Split (MSG-01: slices of same 36 patients randomly mixed!)
        perm = rng.permutation(len(X_pool))
        n_va = int(0.22 * len(X_pool))
        va_idx, tr_idx = perm[:n_va], perm[n_va:]
        leaky_runs.append(train_condition(X_pool[tr_idx], y_pool[tr_idx], X_pool[va_idx], y_pool[va_idx], X_te, y_te, seed=sd, buggy_sigmoid=False))

    def agg(runs):
        out = {}
        for k in runs[0]:
            vals = [r[k] for r in runs]
            out[k + "_mean"] = round(float(np.mean(vals)), 4)
            out[k + "_std"]  = round(float(np.std(vals)), 4)
        out["runs"] = runs
        return out

    # 3. Dynamic Metamorphic Oracle on Clean vs. Buggy Double-Sigmoid Model
    oracle_clean = [r.to_dict() for r in run_metamorphic_oracle(MedUNet2D(32, buggy_sigmoid=False), (4, 1, 96, 96), nn.BCEWithLogitsLoss())]
    oracle_buggy = [r.to_dict() for r in run_metamorphic_oracle(MedUNet2D(32, buggy_sigmoid=True),  (4, 1, 96, 96), nn.BCEWithLogitsLoss())]

    # 4. Green Efficiency Profiling (FP32 vs AMP-FP16 at 128x128 & 256x256 clinical resolutions)
    green_fp32_128 = profile_green_efficiency(MedUNet2D(32), (8, 1, 128, 128), use_amp=False, iters=25).to_dict()
    green_amp_128  = profile_green_efficiency(MedUNet2D(32), (8, 1, 128, 128), use_amp=True,  iters=25).to_dict()
    green_fp32_256 = profile_green_efficiency(MedUNet2D(32), (8, 1, 256, 256), use_amp=False, iters=20).to_dict()
    green_amp_256  = profile_green_efficiency(MedUNet2D(32), (8, 1, 256, 256), use_amp=True,  iters=20).to_dict()

    # 5. Live Autograd Memory Leak (MSG-11)
    mem_leak = measure_autograd_memory_leak(steps=24)

    # 6. Read-Only Wild Codebase Audit (override via MEDSEGGUARD_WILD_TARGET env var)
    import os
    wild_target = Path(os.environ.get("MEDSEGGUARD_WILD_TARGET", str(ROOT / "benchmarks" / "medsegbench_se")))
    t0 = time.perf_counter()
    wild_by_file = analyze_directory(wild_target, mode="full") if wild_target.exists() else {}
    wild_ms = (time.perf_counter() - t0) * 1000.0
    wild_findings = [f for fl in wild_by_file.values() for f in fl]
    wild_loc = sum(len(Path(p).read_text(encoding="utf-8", errors="ignore").splitlines()) for p in wild_by_file)
    wild_aibom = generate_med_aibom(wild_target, wild_findings, oracle_clean, green_amp_256)
    (RESULTS_DIR / "sample_medaibom.json").write_text(json.dumps(wild_aibom, indent=2), encoding="utf-8")
    render_html_report(wild_aibom, RESULTS_DIR / "sample_audit_dashboard.html")

    # Also generate an example FAIL dashboard on a defective benchmark file for demo
    bug_sample = ROOT / "benchmarks" / "medsegbench_se" / "bug_01_brain_mri.py"
    if bug_sample.exists():
        from medsegguard import analyze_file
        bf = analyze_file(bug_sample, mode="full")
        bug_aibom = generate_med_aibom(bug_sample, bf, oracle_buggy, green_fp32_256)
        (RESULTS_DIR / "demo_bug01_aibom.json").write_text(json.dumps(bug_aibom, indent=2), encoding="utf-8")
        render_html_report(bug_aibom, RESULTS_DIR / "demo_bug01_dashboard.html")

    payload = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "clinical_conditions": {
            "clean_patient_split": agg(clean_runs),
            "leaky_slice_split_msg01": agg(leaky_runs),
            "double_sigmoid_msg04": agg(dsig_runs),
        },
        "autograd_leak_msg11": mem_leak,
        "green_profiling_msg12": {
            "res_128_fp32": green_fp32_128,
            "res_128_amp": green_amp_128,
            "res_256_fp32": green_fp32_256,
            "res_256_amp": green_amp_256,
        },
        "dynamic_oracle": {
            "clean_model": oracle_clean,
            "buggy_sigmoid_model": oracle_buggy,
        },
        "wild_codebase_audit": {
            "target": str(wild_target),
            "files_scanned": len(wild_by_file),
            "total_loc": wild_loc,
            "elapsed_ms": round(wild_ms, 2),
            "loc_per_sec": round(wild_loc / max(1e-6, wild_ms / 1000.0), 1),
            "total_findings": len(wild_findings),
            "by_rule": {r: sum(1 for f in wild_findings if f.rule_id == r) for r in sorted({f.rule_id for f in wild_findings})},
            "trust_score": wild_aibom["summary"]["clinical_trust_score"],
        },
    }
    (RESULTS_DIR / "clinical_gpu_experiments.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "device": payload["device"],
        "clean": {k: v for k, v in payload["clinical_conditions"]["clean_patient_split"].items() if k != "runs"},
        "leaky_msg01": {k: v for k, v in payload["clinical_conditions"]["leaky_slice_split_msg01"].items() if k != "runs"},
        "dsig_msg04": {k: v for k, v in payload["clinical_conditions"]["double_sigmoid_msg04"].items() if k != "runs"},
        "autograd_leak": {k: v for k, v in mem_leak.items() if "trace" not in k},
        "green_256": {"fp32": green_fp32_256, "amp": green_amp_256},
        "wild_audit": payload["wild_codebase_audit"],
    }, indent=2))


if __name__ == "__main__":
    run_all_gpu_experiments()
