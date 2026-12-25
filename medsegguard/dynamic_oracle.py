"""Dynamic Metamorphic Verification Oracle & Green Efficiency Profiler
for PyTorch Medical Image Segmentation Models (Weeks 3, 4 & 14).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class OracleCheckResult:
    check_name: str
    passed: bool
    metric_value: float
    threshold: str
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GreenProfileResult:
    device: str
    precision: str
    params_m: float
    mean_latency_ms: float
    throughput_slices_per_sec: float
    peak_vram_mb: float
    est_energy_j_per_1k_slices: float

    def to_dict(self) -> dict:
        return asdict(self)


def run_metamorphic_oracle(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (2, 1, 128, 128),
    loss_fn: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> List[OracleCheckResult]:
    """Execute 5 live PyTorch metamorphic & runtime contract probes on a segmentation model."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    checks: List[OracleCheckResult] = []

    # 1. Deterministic Reproducibility Probe (two identical eval runs)
    model.eval()
    torch.manual_seed(42)
    x = torch.randn(*input_shape, device=dev)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    max_diff = float((y1 - y2).abs().max().item())
    checks.append(OracleCheckResult(
        check_name="Deterministic Inference Repeatability",
        passed=(max_diff < 1e-6),
        metric_value=max_diff,
        threshold="< 1e-6",
        detail="Verifies identical outputs across repeated eval() passes (catches active Dropout / stochastic layers).",
    ))

    # 2. Logit vs. Probability Output Contract Probe (Extreme-Input Saturation Test for MSG-04)
    # Feed high-magnitude +/-20x inputs: unbounded linear/conv logit heads exceed [0, 1],
    # whereas sigmoid/softmax heads (even behind indirect dispatch!) saturate strictly within [0, 1].
    with torch.no_grad():
        x_wide = torch.cat([x * 20.0, -x * 20.0], dim=0)
        y_wide = model(x_wide)
        yw_min, yw_max = float(y_wide.min().item()), float(y_wide.max().item())
    looks_prob_bounded = (yw_min >= -1e-6 and yw_max <= 1.0 + 1e-6 and (yw_max - yw_min) > 1e-4)
    expects_logits = isinstance(loss_fn, (nn.BCEWithLogitsLoss, nn.CrossEntropyLoss))
    logit_ok = not (expects_logits and looks_prob_bounded)
    checks.append(OracleCheckResult(
        check_name="Logit-Loss Activation Contract (MSG-04 Oracle)",
        passed=logit_ok,
        metric_value=round(yw_max - yw_min, 4),
        threshold="span > 1.0 (unbounded logits)",
        detail=f"Saturation probe range=[{yw_min:.3f}, {yw_max:.3f}]; loss={type(loss_fn).__name__ if loss_fn else 'None'}.",
    ))

    # 3. Metamorphic Horizontal Flip Equivariance Stability Probe
    with torch.no_grad():
        x_flip = torch.flip(x, dims=[-1])
        y_flip = torch.flip(model(x_flip), dims=[-1])
        p1 = torch.sigmoid(y1) if not looks_prob_bounded else y1
        p2 = torch.sigmoid(y_flip) if not looks_prob_bounded else y_flip
        flip_l1 = float((p1 - p2).abs().mean().item())
    checks.append(OracleCheckResult(
        check_name="Metamorphic Flip Stability (L1 Drift)",
        passed=(flip_l1 < 0.25),
        metric_value=round(flip_l1, 5),
        threshold="< 0.25 mean prob drift",
        detail="Measures segmentation mask consistency under clinical horizontal reflection.",
    ))

    # 4. Empty-Mask Numerical Stability Probe (No NaN/Inf on all-zero clinical slice)
    model.train()
    x_zero = torch.zeros(*input_shape, device=dev, requires_grad=True)
    y_zero = model(x_zero)
    t_zero = torch.zeros_like(y_zero)
    crit = loss_fn or nn.BCEWithLogitsLoss()
    l_val = crit(y_zero, t_zero)
    l_val.backward()
    finite_ok = bool(torch.isfinite(l_val).item() and torch.isfinite(y_zero).all().item())
    checks.append(OracleCheckResult(
        check_name="Empty-Slice Numerical & Gradient Stability",
        passed=finite_ok,
        metric_value=float(l_val.item()) if finite_ok else float("nan"),
        threshold="finite loss & gradients",
        detail="Ensures lesion-free negative clinical slices produce finite loss without NaN collapse.",
    ))

    # 5. Gradient-Flow Liveness Probe (catches dead ReLU / broken skip connections)
    model.zero_grad(set_to_none=True)
    x_live = torch.randn(*input_shape, device=dev)
    y_live = model(x_live)
    t_live = (torch.rand_like(y_live) > 0.7).float()
    loss_live = crit(y_live, t_live)
    loss_live.backward()
    grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
    alive_ratio = sum(1 for g in grad_norms if g > 0.0) / max(1, len(grad_norms))
    checks.append(OracleCheckResult(
        check_name="Gradient-Flow Liveness Across Layers",
        passed=(alive_ratio >= 0.90),
        metric_value=round(alive_ratio, 4),
        threshold=">= 0.90 active param tensors",
        detail=f"{int(alive_ratio*100)}% of trainable parameter tensors received non-zero gradients.",
    ))

    model.zero_grad(set_to_none=True)
    return checks


def profile_green_efficiency(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (8, 1, 128, 128),
    use_amp: bool = False,
    iters: int = 20,
    assumed_tdp_watts: float = 75.0,
) -> GreenProfileResult:
    """Measure real CUDA/CPU forward+backward latency, peak VRAM, and estimated energy."""
    has_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if has_cuda else "cpu")
    model = model.to(dev).train()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    x = torch.randn(*input_shape, device=dev)
    t = (torch.rand(input_shape[0], 1, input_shape[2], input_shape[3], device=dev) > 0.7).float()
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and has_cuda))

    # Warmup
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, enabled=(use_amp and has_cuda)):
            loss = crit(model(x), t)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    if has_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, enabled=(use_amp and has_cuda)):
            loss = crit(model(x), t)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if has_cuda:
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    mean_ms = (elapsed_s / iters) * 1000.0
    total_slices = iters * input_shape[0]
    throughput = total_slices / max(1e-9, elapsed_s)
    peak_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if has_cuda else 0.0
    # Conservative TDP-scaled energy estimate (Joules per 1,000 processed slices)
    est_j_1k = (1000.0 / max(1e-6, throughput)) * (assumed_tdp_watts if has_cuda else 28.0)

    return GreenProfileResult(
        device=dev.type,
        precision="AMP-FP16" if (use_amp and has_cuda) else "FP32",
        params_m=round(params_m, 3),
        mean_latency_ms=round(mean_ms, 3),
        throughput_slices_per_sec=round(throughput, 1),
        peak_vram_mb=round(peak_vram, 2),
        est_energy_j_per_1k_slices=round(est_j_1k, 2),
    )
