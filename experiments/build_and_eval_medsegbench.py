#!/usr/bin/env python3
"""Experiment 1: Build the 60-program MedSegBench-SE benchmark (36 defective multi-modality
PyTorch medical segmentation scripts + 24 hard-negative clean control scripts) and evaluate
4 static analysis configurations (Regex, Security-Only, AST-Syntax, MedSegGuard-Full).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medsegguard import RULES, analyze_file

BENCH_DIR = ROOT / "benchmarks" / "medsegbench_se"
RESULTS_DIR = ROOT / "results"
BENCH_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODALITIES = [
    ("brain_mri", "Brain Tumor MRI (BraTS-style)"),
    ("liver_ct", "Abdominal Liver CT (LiTS-style)"),
    ("skin_derm", "Skin Lesion Dermoscopy (ISIC-style)"),
    ("colon_polyp", "Colon Polyp Endoscopy (Kvasir-style)"),
    ("retinal_fundus", "Retinal Vessel Fundus (DRIVE-style)"),
    ("breast_us", "Breast Ultrasound (BUSI-style)"),
]


def _make_clean_script(idx: int, mod_slug: str, mod_label: str) -> str:
    """Generate a realistic, clean PyTorch medical segmentation pipeline containing
    hard-negative lexical decoys (safe idioms & comments) that trip naive scanners.
    """
    variant = idx % 4
    seed_block = (
        "torch.manual_seed(42)\n"
        "np.random.seed(42)\n"
        "torch.backends.cudnn.deterministic = True\n"
    )
    if variant == 0:
        # Decoy: comments mentioning train_test_split, torch.load, fit_transform; safe GroupKFold + weights_only=True
        return f'''"""Clean Clinical Segmentation Pipeline ({mod_label}) — Control #{idx:02d}.
Note: Avoid naive train_test_split() or unguarded torch.load() or pre-split fit_transform().
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

{seed_block}

class CleanUNet_{idx}(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU())
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        return self.head(self.enc(x))


def prepare_{mod_slug}_splits(slices, masks, patient_ids):
    gkf = GroupKFold(n_splits=5)
    tr_idx, va_idx = next(gkf.split(slices, masks, groups=patient_ids))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(slices[tr_idx])
    X_val = scaler.transform(slices[va_idx])
    return X_train, X_val, masks[tr_idx], masks[va_idx]


def resize_sample(img, mask):
    img_r = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
    mask_r = F.interpolate(mask, size=(256, 256), mode="nearest")
    return img_r, mask_r


def dice_metric(preds, target, smooth=1e-6):
    inter = (preds * target).sum()
    return (2.0 * inter + smooth) / (preds.sum() + target.sum() + smooth)


def train_and_eval(train_ds, val_ds, ckpt_path):
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    model = CleanUNet_{idx}().cuda()
    state = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    model.load_state_dict(state)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")
    total_loss = 0.0
    for imgs, masks in train_loader:
        imgs, masks = imgs.cuda(), masks.cuda()
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            logits = model(imgs)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total_loss += loss.item()
        probs_vis = torch.sigmoid(logits.detach())
    return total_loss, val_loader, probs_vis


def validate_epoch(model, val_loader):
    model.eval()
    scores = []
    with torch.no_grad():
        for imgs, masks in val_loader:
            logits = model(imgs.cuda())
            probs = torch.sigmoid(logits)
            scores.append(dice_metric((probs > 0.5).float(), masks.cuda()).item())
    return float(np.mean(scores))
'''
    elif variant == 1:
        # Decoy: pinned revision on from_pretrained, safetensors, StratifiedGroupKFold, @torch.no_grad()
        return f'''"""Clean Clinical Segmentation Pipeline ({mod_label}) — Control #{idx:02d}."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.transforms import InterpolationMode, Resize
from transformers import AutoModel
from torch.utils.data import DataLoader

{seed_block}

def load_verified_backbone():
    # Pinned immutable SHA revision prevents upstream weight tampering
    return AutoModel.from_pretrained("med-vision/seg-encoder", revision="c9a4b7e2f103")


def split_patients(mri_slices, labels, patient_ids):
    sgkf = StratifiedGroupKFold(n_splits=5)
    tr, va = next(sgkf.split(mri_slices, labels, groups=patient_ids))
    return mri_slices[tr], mri_slices[va]


def build_transforms():
    img_resize = Resize((256, 256), interpolation=InterpolationMode.BILINEAR)
    mask_resize = Resize((256, 256), interpolation=InterpolationMode.NEAREST)
    return img_resize, mask_resize


@torch.no_grad()
def evaluate_clinical(model, test_ds):
    model.eval()
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    total_dice = 0.0
    for img, gt in test_loader:
        logits = model(img)
        pred = (torch.sigmoid(logits) > 0.5).float()
        inter = (pred * gt).sum()
        dice = (2 * inter + 1e-5) / (pred.sum() + gt.sum() + 1e-5)
        total_dice += float(dice.item())
    return total_dice / max(1, len(test_loader))
'''
    elif variant == 2:
        # Decoy: SHA-256 verified hub download, GroupShuffleSplit, loss.detach().item(), clamped Dice
        return f'''"""Clean Clinical Segmentation Pipeline ({mod_label}) — Control #{idx:02d}."""
import hashlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

{seed_block}

def verify_sha256(path, expected):
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert digest == expected


def load_model(local_ckpt):
    verify_sha256(local_ckpt, "deadbeef")
    model = torch.hub.load("pytorch/vision", "fcn_resnet50", pretrained=True)
    return model


def split_and_norm(ct_images, masks, subject_ids):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, va = next(gss.split(ct_images, masks, groups=subject_ids))
    X_train, X_val = ct_images[tr], ct_images[va]
    mu, sigma = X_train.mean(), X_train.std() + 1e-6
    return (X_train - mu) / sigma, (X_val - mu) / sigma


def safe_iou(pred, target):
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return inter / union.clamp(min=1e-6)


def train_cpu_step(model, loader, opt):
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    for imgs, masks in loader:
        opt.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks.long())
        loss.backward()
        opt.step()
        running_loss += loss.detach().item()
    return running_loss
'''
    else:
        # Decoy: clean local checkpoint + clean train/val split helper + inference_mode
        return f'''"""Clean Clinical Segmentation Pipeline ({mod_label}) — Control #{idx:02d}."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

{seed_block}

def split_by_patient(volume_slices, mask_slices, case_ids):
    unique_cases = np.unique(case_ids)
    val_cases = set(unique_cases[: len(unique_cases) // 5])
    tr_mask = np.array([c not in val_cases for c in case_ids])
    return volume_slices[tr_mask], volume_slices[~tr_mask]


def predict_volume(unet, test_ds, ckpt_file):
    weights = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    unet.load_state_dict(weights)
    unet.eval()
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    outs = []
    with torch.inference_mode():
        for x, _ in test_loader:
            outs.append(torch.sigmoid(unet(x)))
    return outs
'''


def _make_defective_script(idx: int, mod_slug: str, mod_label: str) -> tuple[str, Set[str]]:
    """Generate 36 diverse realistic defective PyTorch medical segmentation pipelines.
    Each file contains 3–4 injected realistic defects across all 12 rules, including
    subtle intra-procedural dataflow patterns AND 3 intentionally challenging dynamic/inter-procedural
    cases (to honestly measure residual static-analysis false negatives!).
    """
    # Balanced schedule covering every rule MSG-01..MSG-12 roughly 9–11 times across 36 buggy files
    pattern = idx % 12
    expected: Set[str] = set()
    parts: List[str] = [
        f'"""Clinical Segmentation Pipeline ({mod_label}) — Benchmark Case #{idx:02d}."""',
        "import pickle",
        "import numpy as np",
        "import torch",
        "import torch.nn as nn",
        "import torch.nn.functional as F",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.preprocessing import StandardScaler",
        "from torch.utils.data import DataLoader",
        "from torchvision.transforms import Resize, RandomHorizontalFlip, Compose",
        "from transformers import AutoModel",
        "",
    ]

    # Decide which exact rules to inject in this file
    rule_bundles = [
        {"MSG-01", "MSG-04", "MSG-09"},
        {"MSG-02", "MSG-05", "MSG-11"},
        {"MSG-03", "MSG-06", "MSG-10"},
        {"MSG-07", "MSG-08", "MSG-12"},
        {"MSG-01", "MSG-02", "MSG-06", "MSG-09"},
        {"MSG-04", "MSG-05", "MSG-11", "MSG-12"},
        {"MSG-03", "MSG-07", "MSG-08", "MSG-10"},
        {"MSG-01", "MSG-05", "MSG-09", "MSG-11"},
        {"MSG-02", "MSG-04", "MSG-07", "MSG-10"},
        {"MSG-03", "MSG-06", "MSG-08", "MSG-12"},
        {"MSG-01", "MSG-04", "MSG-06", "MSG-11"},
        {"MSG-02", "MSG-05", "MSG-09", "MSG-12"},
    ]
    bundle = set(rule_bundles[pattern])
    expected |= bundle

    # Seed pinning unless MSG-08 is injected
    if "MSG-08" not in bundle:
        parts.append("torch.manual_seed(42)\ntorch.backends.cudnn.deterministic = True\n")

    # Model class (returns sigmoid if MSG-04 is injected — tests class-level dataflow!)
    if "MSG-04" in bundle:
        if idx == 34:
            # Challenging inter-procedural/indirect activation case (honest static FN caught by Dynamic Oracle!)
            parts.append("""
def _post_op(fn, tensor):
    return fn(tensor)

class IndirectActUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)
        self.ops = [torch.sigmoid]
    def forward(self, x):
        return _post_op(self.ops[0], self.conv(x))
""")
        else:
            parts.append(f"""
class SegNet_{idx}(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
        self.out_act = nn.Sigmoid()
    def forward(self, x):
        h = self.head(self.conv(x))
        return self.out_act(h)
""")
    else:
        parts.append(f"""
class SegNet_{idx}(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 1, 1)
    def forward(self, x):
        return self.head(self.conv(x))
""")

    # Data prep (MSG-01, MSG-02)
    if "MSG-01" in bundle and "MSG-02" in bundle:
        parts.append(f"""
def prepare_{mod_slug}_data(mri_slices, masks):
    scaler = StandardScaler()
    norm_slices = scaler.fit_transform(mri_slices)
    X_tr, X_val, y_tr, y_val = train_test_split(norm_slices, masks, test_size=0.2)
    return X_tr, X_val, y_tr, y_val
""")
    elif "MSG-01" in bundle:
        parts.append(f"""
def prepare_{mod_slug}_data(ct_slices, masks):
    X_tr, X_val, y_tr, y_val = train_test_split(ct_slices, masks, test_size=0.2, random_state=7)
    return X_tr, X_val, y_tr, y_val
""")
    elif "MSG-02" in bundle:
        if idx == 35:
            # Challenging cross-function normalization leakage (honest inter-procedural static FN!)
            parts.append("""
def _global_stats(arr):
    return arr.mean(), arr.std()

def prepare_norm_split(images, masks, patient_ids):
    mu, sd = _global_stats(images)
    scaled = (images - mu) / (sd + 1e-6)
    from sklearn.model_selection import GroupKFold
    tr, va = next(GroupKFold(n_splits=5).split(scaled, masks, groups=patient_ids))
    return scaled[tr], scaled[va]
""")
        else:
            parts.append(f"""
def prepare_{mod_slug}_data(images, masks, patient_ids):
    from sklearn.model_selection import GroupKFold
    scaled_imgs = (images - images.mean()) / images.std()
    gkf = GroupKFold(n_splits=5)
    tr, va = next(gkf.split(scaled_imgs, masks, groups=patient_ids))
    return scaled_imgs[tr], scaled_imgs[va]
""")

    # Mask resize (MSG-07)
    if "MSG-07" in bundle:
        if idx % 2 == 0:
            parts.append("""
def resize_clinical(img, seg_mask):
    img_r = F.interpolate(img, size=(256, 256), mode="bilinear")
    mask_r = F.interpolate(seg_mask, size=(256, 256), mode="bilinear")
    return img_r, mask_r
""")
        else:
            parts.append("""
def transform_pair(img, mask):
    tf = Resize((256, 256))
    return tf(img), tf(mask)
""")

    # Dice metric (MSG-06)
    if "MSG-06" in bundle:
        parts.append("""
def compute_dice(pred, target):
    intersection = (pred * target).sum()
    return (2.0 * intersection) / (pred.sum() + target.sum())
""")

    # Loader & Supply chain (MSG-03, MSG-09, MSG-10)
    if "MSG-03" in bundle:
        parts.append("""
def build_loaders(val_ds):
    val_tf = RandomHorizontalFlip(p=0.5)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=True)
    return val_loader, val_tf
""")
    if "MSG-09" in bundle:
        if idx % 3 == 0:
            parts.append("""
def load_legacy_meta(meta_pkl):
    with open(meta_pkl, "rb") as fh:
        return pickle.load(fh)
""")
        else:
            parts.append("""
def load_checkpoint(ckpt_path):
    return torch.load(ckpt_path, map_location="cpu")
""")
    if "MSG-10" in bundle:
        if idx % 2 == 0:
            parts.append("""
def load_remote_encoder():
    return AutoModel.from_pretrained("clinical-ai/med-vit-base")
""")
        else:
            parts.append("""
def load_hub_seg():
    return torch.hub.load("mateuszbuda/brain-segmentation-pytorch", "unet", pretrained=True)
""")

    # Validation function (MSG-05)
    if "MSG-05" in bundle:
        parts.append("""
def validate_model(model, val_loader):
    preds = []
    for img, _ in val_loader:
        out = model(img)
        preds.append(out)
    return preds
""")

    # Training step (MSG-04, MSG-08, MSG-11, MSG-12)
    need_train = bool({"MSG-04", "MSG-08", "MSG-11", "MSG-12"} & bundle)
    if need_train:
        cls_name = "IndirectActUNet" if ("MSG-04" in bundle and idx == 34) else f"SegNet_{idx}"
        use_cuda = "MSG-12" in bundle
        use_amp = "MSG-12" not in bundle
        loss_var = "seg_obj" if (idx % 2 == 1) else "loss"  # renamed variable tests dataflow vs syntax!
        acc_expr = loss_var if "MSG-11" in bundle else f"{loss_var}.item()"
        if idx == 31 and "MSG-11" in bundle:
            # Challenging list-append autograd retention (honest static FN!)
            acc_line = f"        loss_history.append({loss_var})"
        else:
            acc_line = f"        epoch_loss += {acc_expr}"
        dev_line = "        x, y = x.cuda(), y.cuda()" if use_cuda else "        x, y = x, y"
        if use_amp and use_cuda:
            fwd_block = f"""        with torch.amp.autocast("cuda"):
            preds = net(x)
            {loss_var} = criterion(preds, y)"""
        else:
            fwd_block = f"""        preds = net(x)
        {loss_var} = criterion(preds, y)"""
        parts.append(f"""
def train_step(loader, opt):
    net = {cls_name}()
    criterion = nn.BCEWithLogitsLoss()
    epoch_loss = 0.0
    loss_history = []
    for x, y in loader:
{dev_line}
        opt.zero_grad()
{fwd_block}
        {loss_var}.backward()
        opt.step()
{acc_line}
    return epoch_loss, loss_history
""")

    return "\n".join(parts), expected


def build_benchmark() -> List[dict]:
    # Clean previous generated files
    for p in BENCH_DIR.glob("*.py"):
        p.unlink()

    manifest = []
    # 36 Defective Pipelines
    for i in range(1, 37):
        mod_slug, mod_label = MODALITIES[(i - 1) % len(MODALITIES)]
        src, expected = _make_defective_script(i, mod_slug, mod_label)
        fpath = BENCH_DIR / f"bug_{i:02d}_{mod_slug}.py"
        fpath.write_text(src, encoding="utf-8")
        manifest.append({
            "file": fpath.name,
            "category": "defective",
            "modality": mod_label,
            "expected_rules": sorted(expected),
            "loc": len(src.splitlines()),
        })

    # 24 Hard-Negative Clean Controls
    for i in range(1, 25):
        mod_slug, mod_label = MODALITIES[(i - 1) % len(MODALITIES)]
        src = _make_clean_script(i, mod_slug, mod_label)
        fpath = BENCH_DIR / f"clean_{i:02d}_{mod_slug}.py"
        fpath.write_text(src, encoding="utf-8")
        manifest.append({
            "file": fpath.name,
            "category": "clean_hard_negative",
            "modality": mod_label,
            "expected_rules": [],
            "loc": len(src.splitlines()),
        })

    (BENCH_DIR / "ground_truth.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr  = fp / (fp + tn) if (fp + tn) else 0.0
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc  = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mcc": round(mcc, 4),
        "fpr": round(fpr, 4),
    }


def evaluate_all(manifest: List[dict]) -> dict:
    all_rules = sorted(RULES.keys())
    modes = ["regex", "security_only", "ast_syntax", "full"]
    mode_results = {}
    decision_vectors: Dict[str, List[int]] = {}  # 1 = correct decision, 0 = wrong decision (720 cells)

    for mode in modes:
        tp = fp = tn = fn = 0
        per_rule = {r: [0, 0, 0, 0] for r in all_rules}  # tp, fp, tn, fn
        per_pillar: Dict[str, List[int]] = {}
        clean_fp_files = 0
        correct_vec: List[int] = []

        t0 = time.perf_counter()
        for entry in manifest:
            fpath = BENCH_DIR / entry["file"]
            expected = set(entry["expected_rules"])
            detected = {f.rule_id for f in analyze_file(fpath, mode=mode)}
            if entry["category"] == "clean_hard_negative" and len(detected) > 0:
                clean_fp_files += 1

            for r in all_rules:
                pillar = RULES[r].pillar
                if pillar not in per_pillar:
                    per_pillar[pillar] = [0, 0, 0, 0]
                is_pos = r in expected
                pred_pos = r in detected
                if is_pos and pred_pos:
                    tp += 1; per_rule[r][0] += 1; per_pillar[pillar][0] += 1; correct_vec.append(1)
                elif not is_pos and pred_pos:
                    fp += 1; per_rule[r][1] += 1; per_pillar[pillar][1] += 1; correct_vec.append(0)
                elif not is_pos and not pred_pos:
                    tn += 1; per_rule[r][2] += 1; per_pillar[pillar][2] += 1; correct_vec.append(1)
                else:
                    fn += 1; per_rule[r][3] += 1; per_pillar[pillar][3] += 1; correct_vec.append(0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        overall = compute_metrics(tp, fp, tn, fn)
        overall["latency_ms_per_file"] = round(elapsed_ms / len(manifest), 3)
        overall["clean_control_fp_files"] = clean_fp_files
        overall["clean_control_total"] = sum(1 for e in manifest if e["category"] == "clean_hard_negative")
        overall["per_pillar"] = {p: compute_metrics(*vals) for p, vals in per_pillar.items()}
        overall["per_rule"] = {r: compute_metrics(*vals) for r, vals in per_rule.items()}
        mode_results[mode] = overall
        decision_vectors[mode] = correct_vec

    # Exact McNemar's test (two-sided binomial on discordant pairs): Full vs each baseline
    mcnemar = {}
    full_v = decision_vectors["full"]
    for base in ["regex", "security_only", "ast_syntax"]:
        bv = decision_vectors[base]
        b_right_f_wrong = sum(1 for a, b in zip(full_v, bv) if a == 0 and b == 1)
        f_right_b_wrong = sum(1 for a, b in zip(full_v, bv) if a == 1 and b == 0)
        n_disc = b_right_f_wrong + f_right_b_wrong
        pval = float(binomtest(f_right_b_wrong, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
        mcnemar[f"full_vs_{base}"] = {
            "full_only_correct": f_right_b_wrong,
            "baseline_only_correct": b_right_f_wrong,
            "p_value": pval,
        }

    total_defects = sum(len(e["expected_rules"]) for e in manifest)
    total_loc = sum(e["loc"] for e in manifest)
    summary = {
        "benchmark": "MedSegBench-SE v1.0",
        "total_files": len(manifest),
        "defective_files": sum(1 for e in manifest if e["category"] == "defective"),
        "clean_hard_negative_files": sum(1 for e in manifest if e["category"] == "clean_hard_negative"),
        "total_audit_decisions": len(manifest) * len(all_rules),
        "total_injected_defects": total_defects,
        "total_loc": total_loc,
        "modes": mode_results,
        "mcnemar_tests": mcnemar,
    }
    (RESULTS_DIR / "benchmark_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    manifest = build_benchmark()
    res = evaluate_all(manifest)
    print(f"=== MedSegBench-SE ({res['total_files']} files, {res['total_injected_defects']} defects, {res['total_loc']} LOC) ===")
    for mode, m in res["modes"].items():
        print(
            f"  {mode:14s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
            f"MCC={m['mcc']:.3f} FPR={m['fpr']:.4f} | TP={m['TP']} FP={m['FP']} FN={m['FN']} "
            f"| CleanFP={m['clean_control_fp_files']}/{m['clean_control_total']} | {m['latency_ms_per_file']:.2f} ms/file"
        )
    print("McNemar exact p-values:", json.dumps(res["mcnemar_tests"], indent=2))
