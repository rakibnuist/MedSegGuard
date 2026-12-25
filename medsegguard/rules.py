"""Rule catalog for MedSegGuard (12 silent clinical-AI software defect rules across 4 pillars)."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    name: str
    pillar: str
    severity: str       # CRITICAL, HIGH, MEDIUM, LOW
    cwe_or_tag: str
    description: str
    remediation: str


@dataclass
class Finding:
    rule_id: str
    file_path: str
    line: int
    severity: str
    pillar: str
    message: str
    evidence: str
    remediation: str
    analyzer_stage: str = "AST+Dataflow"

    def to_dict(self) -> dict:
        return asdict(self)


RULES: Dict[str, RuleSpec] = {
    "MSG-01": RuleSpec(
        rule_id="MSG-01",
        name="Patient-Level Slice Split Leakage",
        pillar="Clinical Data & Eval Hygiene",
        severity="CRITICAL",
        cwe_or_tag="DATA-LEAK-01",
        description=(
            "Randomly splits 2D medical slices using train_test_split/random_split without "
            "patient-ID grouping (e.g., GroupKFold), leaking correlated slices of the same "
            "patient across train and validation/test sets."
        ),
        remediation=(
            "Group splits strictly by patient_id using GroupKFold, StratifiedGroupKFold, or "
            "GroupShuffleSplit before extracting 2D slices."
        ),
    ),
    "MSG-02": RuleSpec(
        rule_id="MSG-02",
        name="Pre-Split Normalization Statistics Leakage",
        pillar="Clinical Data & Eval Hygiene",
        severity="HIGH",
        cwe_or_tag="DATA-LEAK-02",
        description=(
            "Computes dataset-wide normalization statistics (fit_transform / global mean & std) "
            "on the unsplit dataset prior to train/validation/test partitioning."
        ),
        remediation=(
            "Split by patient first; fit scalers or compute intensity mean/std strictly on "
            "X_train, then call transform() on validation and test splits."
        ),
    ),
    "MSG-03": RuleSpec(
        rule_id="MSG-03",
        name="Validation/Test Loader Shuffle or Stochastic Augmentation",
        pillar="Clinical Data & Eval Hygiene",
        severity="MEDIUM",
        cwe_or_tag="EVAL-CONTAM-03",
        description=(
            "Enables shuffle=True or random geometric/intensity augmentation inside a "
            "validation or test DataLoader, breaking deterministic slice-to-mask tracking."
        ),
        remediation=(
            "Set shuffle=False on validation/test DataLoaders and restrict test transforms "
            "to deterministic resizing and normalization."
        ),
    ),
    "MSG-04": RuleSpec(
        rule_id="MSG-04",
        name="Double-Sigmoid / Logit-Loss Activation Mismatch",
        pillar="Segmentation Semantics & Numerics",
        severity="CRITICAL",
        cwe_or_tag="SEM-NUM-04",
        description=(
            "Passes sigmoid- or softmax-activated probabilities into BCEWithLogitsLoss or "
            "CrossEntropyLoss, which apply internal sigmoid/log-softmax—silently compressing "
            "gradients and corrupting segmentation calibration."
        ),
        remediation=(
            "Return raw unnormalized logits from model.forward() when using BCEWithLogitsLoss "
            "or CrossEntropyLoss; apply sigmoid/softmax only at metric/inference time."
        ),
    ),
    "MSG-05": RuleSpec(
        rule_id="MSG-05",
        name="Missing model.eval() or torch.no_grad() in Validation",
        pillar="Segmentation Semantics & Numerics",
        severity="HIGH",
        cwe_or_tag="SEM-STATE-05",
        description=(
            "Runs validation or inference loops without setting model.eval() and entering "
            "torch.no_grad() / torch.inference_mode(), corrupting BatchNorm running stats, "
            "keeping Dropout active, and inflating GPU VRAM."
        ),
        remediation=(
            "Call model.eval() before validation and wrap forward passes inside "
            "'with torch.no_grad():' (or torch.inference_mode())."
        ),
    ),
    "MSG-06": RuleSpec(
        rule_id="MSG-06",
        name="Unsmoothed Dice/IoU Division-by-Zero on Empty Masks",
        pillar="Segmentation Semantics & Numerics",
        severity="MEDIUM",
        cwe_or_tag="NUM-NAN-06",
        description=(
            "Computes Dice or IoU overlap without an epsilon/smooth stabilizer in the "
            "denominator, producing NaN on lesion-free (negative) clinical slices."
        ),
        remediation=(
            "Add a smoothing constant (e.g., smooth=1e-6) to numerator and denominator, or "
            "clamp the denominator with .clamp(min=1e-6)."
        ),
    ),
    "MSG-07": RuleSpec(
        rule_id="MSG-07",
        name="Bilinear Interpolation Corrupting Discrete Segmentation Masks",
        pillar="Segmentation Semantics & Numerics",
        severity="HIGH",
        cwe_or_tag="MASK-CORRUPT-07",
        description=(
            "Resizes discrete segmentation masks with bilinear/bicubic interpolation instead of "
            "nearest-neighbor interpolation, fabricating invalid fractional boundary labels."
        ),
        remediation=(
            "Use InterpolationMode.NEAREST (torchvision) or mode='nearest' (F.interpolate) "
            "for all ground-truth mask resizing."
        ),
    ),
    "MSG-08": RuleSpec(
        rule_id="MSG-08",
        name="Non-Deterministic Clinical Training Pipeline",
        pillar="Segmentation Semantics & Numerics",
        severity="MEDIUM",
        cwe_or_tag="REPRO-08",
        description=(
            "Training entrypoint omits explicit random seed pinning (torch.manual_seed and "
            "cudnn.deterministic), preventing reproducible clinical model validation."
        ),
        remediation=(
            "Seed Python, NumPy, and PyTorch (torch.manual_seed / cuda.manual_seed_all) and "
            "set torch.backends.cudnn.deterministic = True."
        ),
    ),
    "MSG-09": RuleSpec(
        rule_id="MSG-09",
        name="Unsafe Checkpoint Deserialization RCE (torch.load / pickle)",
        pillar="AI Supply-Chain Security",
        severity="CRITICAL",
        cwe_or_tag="CWE-502",
        description=(
            "Invokes torch.load() without weights_only=True or loads untrusted checkpoints via "
            "pickle.load / joblib.load, exposing clinical pipelines to arbitrary code execution."
        ),
        remediation=(
            "Pass weights_only=True to torch.load() or migrate model weights to the "
            "safetensors format."
        ),
    ),
    "MSG-10": RuleSpec(
        rule_id="MSG-10",
        name="Unpinned Remote Weight / Hub Model Loading",
        pillar="AI Supply-Chain Security",
        severity="HIGH",
        cwe_or_tag="CWE-494",
        description=(
            "Downloads remote pretrained weights via from_pretrained() or torch.hub.load() "
            "without pinning an immutable commit revision or verifying a SHA-256 digest."
        ),
        remediation=(
            "Pin an immutable commit SHA (revision='<40-char-sha>') or verify local checkpoint "
            "integrity via hashlib.sha256 before loading."
        ),
    ),
    "MSG-11": RuleSpec(
        rule_id="MSG-11",
        name="Autograd Graph Memory Leak in Loss Accumulation",
        pillar="Green SE & Deployment",
        severity="HIGH",
        cwe_or_tag="CWE-401",
        description=(
            "Accumulates an attached PyTorch loss tensor (total_loss += loss) inside a loop "
            "without .item() or .detach(), retaining the entire computation graph in GPU VRAM."
        ),
        remediation=(
            "Extract scalar values with loss.item() or loss.detach().cpu() before accumulating "
            "epoch metrics."
        ),
    ),
    "MSG-12": RuleSpec(
        rule_id="MSG-12",
        name="FP32-Only CUDA Medical Training Loop (Missing AMP)",
        pillar="Green SE & Deployment",
        severity="LOW",
        cwe_or_tag="GREEN-AMP-12",
        description=(
            "Runs CUDA backward training iterations in full FP32 without automatic mixed "
            "precision (torch.amp.autocast), incurring avoidable GPU memory and energy overhead."
        ),
        remediation=(
            "Wrap forward & loss computation in torch.amp.autocast('cuda') paired with "
            "torch.amp.GradScaler('cuda')."
        ),
    ),
}
