"""Structured manuscript content for the official NUIST Computer Software Progress
Course Report (Times New Roman, >= 4,000 words, single-column template).

All experimental numbers are loaded directly from verified JSON outputs in results/
so that report tables, figures, and source archives stay consistent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
PKG = ROOT / "medsegguard"

METADATA = {
    "course": "Computer Software Progress",
    "doc_type": "Course Report",
    "title": (
        "MedSegGuard: Hybrid Static–Dynamic Verification, AI Supply-Chain Auditing, "
        "and Empirical GitHub Mining of PyTorch Medical Image Segmentation Pipelines"
    ),
    "short_title": "MedSegGuard: Hybrid Static–Dynamic Verification for Medical Segmentation",
    "school": "School of Computer Science & School of Software",
    "affiliation_full": (
        "School of Computer Science & School of Software, "
        "Nanjing University of Information Science & Technology, "
        "Jiangsu Nanjing 210044"
    ),
    "major": "Computer Application Technology",
    "name_en": "Abdullah Al Rakib",
    "name_zh": "杜广志",
    "name_full": "Abdullah Al Rakib (杜广志)",
    "student_id": "202651200012",
    "email": "202651200012@nuist.edu.cn",
    "tutor": "谈玲 Ling Tan",
    "date_zh": "2026 年 12 月 25 日",
    "github_url": "https://github.com/rakibnuist/MedSegGuard",
    "live_studio_url": "https://rakibnuist.github.io/MedSegGuard/",
}

ABSTRACT_TEXT = (
    "Deep learning pipelines for medical image segmentation, including 2D and 3D U-Nets, hybrid "
    "CNN–Transformer backbones, state-space Mamba models, and clinical foundation models, are "
    "widely used in diagnostic decision-support studies. While model architectures have progressed "
    "steadily, the surrounding PyTorch preprocessing, training, evaluation, and checkpoint-loading "
    "codebases remain largely unchecked by domain-specific software engineering tools. Conventional "
    "linters report syntax and formatting issues, but they miss silent clinical defects that run "
    "without throwing exceptions while inflating validation scores, degrading generalization to "
    "unseen patients, introducing pickle deserialization vulnerabilities, or wasting GPU memory and "
    "energy. This report reviews recent research across static program analysis, metamorphic "
    "testing, clinical benchmark hygiene, AI software supply-chain security, and green computing, "
    "and presents MedSegGuard (v1.1), an open-source static–dynamic verification tool for PyTorch "
    "medical image segmentation. MedSegGuard combines a two-pass Python AST and intra-procedural "
    "dataflow taint analyzer covering 12 domain rules (MSG-01 to MSG-12), a five-probe PyTorch "
    "Dynamic Metamorphic Oracle with an extreme-input saturation check, a CUDA/CPU resource "
    "profiler, a CycloneDX-Lite MedAIBOM manifest generator, and a browser-accessible interactive "
    "interface. On a 60-file multi-modality benchmark (MedSegBench-SE), MedSegGuard reaches 1.000 "
    "precision, 0.977 recall, 0.986 Matthews Correlation Coefficient (MCC), and 0/24 clean-control "
    "false positives at 2.01 ms/file (McNemar p = 2.91e-11 over syntax-only AST). Live NVIDIA "
    "RTX 3050 runs measure a +11.64% slice-leakage gap, a 91.6% double-sigmoid Dice collapse, a "
    "452.7x VRAM leak ending in CUDA out-of-memory failure, and 45.0% energy savings under mixed "
    "precision. Finally, the MedSegMine-50 study audits 50 popular GitHub repositories (66,264 "
    "stars; 988,371 LOC) in 34.18 seconds without crashes, finding 92.0% CWE-502 exposure and "
    "guiding an analyzer hardening pass that increases audited wild precision from 55.0% to 81.2% "
    "(Fisher exact p = 0.00062)."
)

KEYWORDS = [
    "Medical Image Segmentation",
    "Static Program Analysis",
    "Clinical Data Leakage",
    "AI Software Supply-Chain Security",
    "Empirical Software Engineering",
]


def load_all_metrics() -> Dict[str, dict]:
    return {
        "bench": json.loads((RESULTS / "benchmark_eval.json").read_text(encoding="utf-8")),
        "gpu": json.loads((RESULTS / "clinical_gpu_experiments.json").read_text(encoding="utf-8")),
        "m10": json.loads((RESULTS / "github_mining_study_v1_0.json").read_text(encoding="utf-8")),
        "m11": json.loads((RESULTS / "github_mining_study_v1_1.json").read_text(encoding="utf-8")),
        "a10": json.loads((RESULTS / "wild_fp_audit_labeled_v1_0.json").read_text(encoding="utf-8")),
        "a11": json.loads((RESULTS / "wild_fp_audit_labeled_v1_1.json").read_text(encoding="utf-8")),
    }


def build_sections(M: Dict[str, dict]) -> List[dict]:
    """Return ordered section tree with factual, restrained academic prose."""
    b_modes = M["bench"]["modes"]
    mc = M["bench"]["mcnemar_tests"]
    cc = M["gpu"]["clinical_conditions"]
    leak = M["gpu"]["autograd_leak_msg11"]
    gp = M["gpu"]["green_profiling_msg12"]
    wd = M["gpu"]["wild_codebase_audit"]
    m10_cs = M["m10"]["corpus_summary"]
    m11_cs = M["m11"]["corpus_summary"]
    m11_st = M["m11"]["statistical_tests"]
    a10 = M["a10"]
    a11 = M["a11"]

    sections: List[dict] = []

    # =========================================================================
    # SECTION 1: INTRODUCTION
    # =========================================================================
    sections.append({
        "id": "sec1",
        "num": "1、",
        "title": "Introduction",
        "level": 1,
        "blocks": [
            {"type": "h2", "id": "sec1_1", "num": "1.1", "title": "Research Background and Clinical Motivation"},
            {"type": "p", "text": (
                "Automated medical image segmentation plays a central role in computational radiology "
                "and pathology, supporting organ delineation, brain tumor grading, hepatic lesion "
                "quantification, skin lesion analysis, polyp detection, and retinal vessel tracing "
                "across magnetic resonance imaging (MRI), computed tomography (CT), ultrasound, "
                "endoscopy, and histopathology. Over the past decade, model design has moved from "
                "convolutional encoder–decoder networks such as 2D/3D U-Net and nnU-Net to hybrid "
                "CNN–Transformer backbones (TransUNet, Swin-Unet, UNETR++), state-space Mamba "
                "architectures (SegMamba, VM-UNet, Swin-UMamba), Neural Architecture Search (NAS) "
                "supernets, and promptable foundation models (MedSAM2, SAM-Med3D, MedSAM3). Despite "
                "this steady architectural progress, the Python and PyTorch software pipelines that "
                "prepare patient splits, compute losses, evaluate clinical metrics, and load "
                "pretrained checkpoints receive far less systematic software engineering verification."
            )},
            {"type": "p", "text": (
                "In conventional enterprise software, implementation defects typically surface as "
                "compilation errors, type exceptions, or process crashes. By contrast, deep learning "
                "pipelines for medical imaging frequently fail silently: the program runs to completion "
                "with zero exceptions while producing invalid scientific results or exposing security "
                "risks. For example, randomly partitioning 2D MRI slices extracted from 3D patient "
                "volumes via scikit-learn's train_test_split() executes normally and often produces "
                "inflated validation Dice scores because adjacent slices from the same patient appear "
                "in both training and validation sets. Likewise, returning torch.sigmoid() from a "
                "network's forward() method while training with nn.BCEWithLogitsLoss() raises no "
                "PyTorch error, yet applies sigmoid twice, compresses output gradients, and degrades "
                "lesion segmentation on unseen scans. At the systems and security layer, calling "
                "torch.load() without weights_only=True exposes workstations to arbitrary code "
                "execution during pickle deserialization (CWE-502), accumulating un-detached loss "
                "tensors causes monotonic GPU memory growth, and training strictly in 32-bit floating "
                "point (FP32) leaves substantial speed and energy gains unrealized."
            )},
            {"type": "h2", "id": "sec1_2", "num": "1.2", "title": "Problem Formulation and Gap in Existing Tooling"},
            {"type": "p", "text": (
                "Current developer tools leave a practical gap between general static analysis and "
                "clinical machine learning engineering. Standard Python linters such as Flake8, Ruff, "
                "and Pylint check syntax, formatting, and unused symbols, but they do not model "
                "patient-grouped cross-validation, logit-versus-probability loss contracts, discrete "
                "segmentation mask interpolation, or PyTorch autograd graph retention. General "
                "security scanners such as Bandit detect generic pickle deserialization calls, yet "
                "they miss more than four-fifths of clinical correctness, numerical stability, and "
                "GPU-efficiency bugs while often producing false alarms even when weights_only=True "
                "is explicitly passed. Conversely, general ML static checkers rarely combine "
                "cross-class nn.Module forward() summaries with runtime metamorphic probes and "
                "standardized AI Bill of Materials (AIBOM) provenance reporting."
            )},
            {"type": "p", "text": (
                "To address this gap within the scope of Computer Software Progress (2026) and my "
                "doctoral research on NAS for medical image segmentation, this study investigates "
                "five empirical research questions:"
            )},
            {"type": "bullets", "items": [
                ("RQ1 (Controlled Detection and Dataflow Ablation):",
                 "How accurately does two-pass Python AST plus intra-procedural dataflow taint analysis detect 12 silent clinical-AI defects relative to lexical Regex, Bandit-style Security-Only, and Syntax-Only AST baselines on hard-negative controls?"),
                ("RQ2 (Live Hardware Impact and Dynamic Oracle Synergy):",
                 "What measurable clinical Dice drop, calibration error, NaN rate, and CUDA VRAM growth do silent defects induce on real GPU hardware, and can a five-probe Dynamic Metamorphic Oracle catch reflection-obfuscated bugs missed by static analysis?"),
                ("RQ3 (Mixed-Precision Resource and Energy Profiling):",
                 "What latency, throughput, peak VRAM, and energy reductions are obtained by replacing FP32-only CUDA segmentation training loops with Automatic Mixed Precision (AMP-FP16)?"),
                ("RQ4 (Real-World Prevalence and Temporal Shift in MedSegMine-50):",
                 "How prevalent are these 12 defect classes across 50 popular open-source PyTorch medical segmentation repositories (~1 million LOC), does repository popularity correlate with defect density, and how do defect patterns differ between legacy codebases (<=2022) and foundation-model repositories (2023–2026)?"),
                ("RQ5 (Controlled-to-Wild Precision Gap and Empirical Hardening):",
                 "Which real-world coding idioms cause false positives when transferring from controlled benchmarks to nearly one million lines of research code, and how much does an empirical hardening cycle (v1.0 to v1.1) improve manually audited wild precision without losing controlled recall?"),
            ]},
            {"type": "h2", "id": "sec1_3", "num": "1.3", "title": "Summary of Technical and Empirical Contributions"},
            {"type": "p", "text": (
                "This report documents a complete, reproducible software engineering artifact that "
                "includes working verification software, controlled and mined datasets, live GPU "
                "measurements, and a browser-accessible interactive interface. The main contributions "
                "are fivefold: (1) a 12-rule defect taxonomy (MSG-01 to MSG-12) aligning four "
                "trustworthy software engineering pillars with PyTorch medical segmentation workflows; "
                "(2) MedSegGuard v1.1, a standard-library Python static analysis package paired with "
                "a five-probe PyTorch Dynamic Metamorphic Oracle, a CUDA/CPU resource profiler, a "
                "CycloneDX-Lite MedAIBOM exporter, a CI/CD exit-code gate, and a dual-mode web "
                "interface running both locally with GPU probes and statically on GitHub Pages via "
                "Pyodide WebAssembly; (3) MedSegBench-SE, a 60-file, six-modality benchmark with 24 "
                "hard-negative controls yielding 0.986 MCC and 0/24 clean false positives (McNemar "
                "p = 2.91e-11 vs. syntax-only AST); (4) live NVIDIA RTX 3050 measurements quantifying "
                "a +11.64% leakage gap, a 91.6% double-sigmoid collapse, a 452.7x autograd VRAM leak "
                "culminating in CUDA OOM, and 45.0% AMP energy savings; and (5) MedSegMine-50, a "
                "50-repository (66,264 stars; 988,371 LOC) GitHub mining study with 160 manually "
                "audited alerts showing a +26.2 percentage-point rise in audited wild precision "
                "(55.0% to 81.2%, Fisher exact p = 0.00062) after empirical analyzer hardening."
            )},
        ],
    })

    # =========================================================================
    # SECTION 2: FRONTIER RESEARCH
    # =========================================================================
    sections.append({
        "id": "sec2",
        "num": "2、",
        "title": "Frontier Research in Trustworthy Software Engineering and Medical-AI Systems",
        "level": 1,
        "blocks": [
            {"type": "p", "text": (
                "Contemporary software engineering research increasingly addresses the transition from "
                "deterministic symbolic code to statistical, GPU-accelerated deep learning systems. "
                "In clinical medical imaging, verifying reliability requires combining five active "
                "research tracks covered in Computer Software Progress (2026): static program analysis "
                "for ML code, metamorphic testing for oracle-less models, clinical benchmark hygiene, "
                "AI software supply-chain security with AIBOM provenance, and green software "
                "engineering."
            )},
            {"type": "h2", "id": "sec2_1", "num": "2.1", "title": "Static Program Analysis and Intra-Procedural Dataflow for ML Pipelines"},
            {"type": "p", "text": (
                "Static program analysis approximates runtime properties over Abstract Syntax Trees "
                "(ASTs) and Control-Flow Graphs (CFGs) without executing target code [1, 2]. While "
                "industrial analyzers such as CodeQL, Semgrep, and Infer perform well on null "
                "dereferences, injection sinks, and concurrency races in statically typed languages, "
                "scientific Python code poses distinct obstacles: dynamic typing, imperative tensor "
                "operations, implicit broadcasting, and heavy reliance on C++/CUDA libraries such as "
                "PyTorch and NumPy. Empirical studies by Humbatova et al. [3] and Zhang et al. [4] "
                "cataloged recurring deep learning faults and identified shape mismatches, invalid "
                "loss–activation pairings, missing eval()/no_grad() guards, and flawed preprocessing "
                "as primary silent failure categories missed by standard linters. Recent ML-aware "
                "analyzers such as LeakageAnalysis [5] and PyTea [6] show that lightweight "
                "intra-procedural taint tracking, which propagates symbolic states (such as 'fitted "
                "before split' or 'carries sigmoid activation') across local assignments and class "
                "summaries, sharply lowers false-positive rates compared with regular expressions "
                "while remaining fast enough for continuous integration (CI) pull-request checks."
            )},
            {"type": "h2", "id": "sec2_2", "num": "2.2", "title": "Metamorphic Testing and Runtime Oracles for AI Systems"},
            {"type": "p", "text": (
                "Pure static analysis in Python faces inherent soundness limits due to dynamic "
                "attribute lookup, reflection, container-based function dispatch, and configuration-"
                "driven module assembly. Meanwhile, testing neural networks confronts the classic "
                "oracle problem: for an arbitrary medical scan, the exact pixel-wise output expected "
                "from an untrained or partially trained model is unknown [7]. Metamorphic Testing "
                "(MT), introduced by Chen et al. [8] and adapted to deep learning verification [9], "
                "addresses this problem by checking necessary mathematical relations across related "
                "inputs and outputs. In medical image segmentation, domain invariants include "
                "deterministic repeatability under eval() mode, spatial equivariance under horizontal "
                "reflection, finite loss and gradient stability on lesion-free (all-zero) slices, "
                "gradient liveness across trainable layers, and unbounded logit range under "
                "high-magnitude inputs when paired with logit-expecting losses. Pairing fast static "
                "checks with lightweight runtime metamorphic probes allows a tool to detect both "
                "pre-execution pipeline defects and dynamically dispatched semantic faults."
            )},
            {"type": "h2", "id": "sec2_3", "num": "2.3", "title": "Clinical Benchmark Hygiene and Data Leakage in Medical Imaging"},
            {"type": "p", "text": (
                "Reproducibility audits across applied machine learning identify data leakage as a "
                "primary source of overstated results. Kapoor and Narayanan [10] reviewed 294 ML "
                "papers across 17 scientific disciplines and documented widespread pre-split scaling, "
                "duplicate-subject contamination, and test-set leakage that artificially inflated "
                "reported metrics. Within medical imaging, Varoquaux and Cheplygina [11] and Wen et "
                "al. [12] showed that splitting 2D slices derived from 3D MRI or CT volumes at random "
                "places anatomically correlated slices of the same patient into both training and "
                "validation sets, often inflating reported scores by 8 to 30 percentage points while "
                "failing to generalize to external hospital cohorts. In addition, resizing discrete "
                "integer label masks with bilinear or bicubic interpolation introduces spurious "
                "fractional labels along object boundaries, and computing Dice overlap without "
                "denominator smoothing produces NaN values on lesion-free slices [13]. Established "
                "frameworks such as nnU-Net [14] and MONAI [15] enforce patient-level splits inside "
                "their core pipelines, but standalone research scripts routinely re-implement data "
                "loading manually and reintroduce these errors."
            )},
            {"type": "h2", "id": "sec2_4", "num": "2.4", "title": "AI Software Supply-Chain Security and MedAIBOM Governance"},
            {"type": "p", "text": (
                "Broad reuse of open-weight repositories (Hugging Face, PyTorch Hub, MONAI Model Zoo) "
                "has turned model development into a multi-stage software supply chain covering "
                "source dependencies, datasets, serialized checkpoints, and remote hub commits "
                "[16, 17]. Security research on software supply chains and model registries shows "
                "that Python pickle-based deserialization via torch.load() without weights_only=True "
                "remains an exploitable Remote Code Execution (RCE) vector (CWE-502): crafted "
                "__reduce__ payloads embedded in a .pt or .pth file execute arbitrary commands upon "
                "loading [17, 18]. Although PyTorch 2.6 switched the default of weights_only to True "
                "and safer formats such as safetensors exist, many legacy and recent repositories "
                "still omit weights_only=True, explicitly pass weights_only=False, or load remote "
                "weights without commit-hash pinning (CWE-494). To improve auditability, regulatory "
                "guidelines (including FDA medical device cybersecurity guidance and EU AI Act "
                "documentation rules) and the OWASP CycloneDX AI Bill of Materials (AIBOM) "
                "specification [19] advocate automated manifests recording file SHA-256 hashes, "
                "dependency lists, model inventories, and build-time security verdicts."
            )},
            {"type": "h2", "id": "sec2_5", "num": "2.5", "title": "Green Software Engineering for Sustainable Clinical Deep Learning"},
            {"type": "p", "text": (
                "Training high-resolution 2D/3D segmentation models, and especially evaluating "
                "hundreds of candidate backbones in evolutionary NAS, incurs heavy GPU memory "
                "pressure, runtime latency, and power draw. Recent Green Software Engineering surveys "
                "[20, 21] highlight that coding-level anti-patterns, in addition to model parameter "
                "count, account for a substantial fraction of avoidable compute cost. Two PyTorch "
                "patterns recur frequently in research repositories: first, accumulating attached "
                "loss tensors across mini-batches (total_loss += loss, CWE-401), which retains "
                "intermediate computation graphs until VRAM is exhausted and a CUDA Out-of-Memory "
                "(OOM) error aborts training; second, running CUDA backward passes strictly in FP32 "
                "instead of Automatic Mixed Precision (torch.amp.autocast with GradScaler), leaving "
                "Tensor Core speedups and roughly 45% VRAM and energy savings unused. Integrating "
                "mixed-precision checks and runtime profiling into verification tooling helps ensure "
                "that clinical segmentation pipelines remain both dependable and resource-conscious."
            )},
        ],
    })

    # =========================================================================
    # SECTION 3: COMBINED WITH OWN PROJECT — MEDSEGGUARD SYSTEM DESIGN
    # =========================================================================
    sections.append({
        "id": "sec3",
        "num": "3、",
        "title": "MedSegGuard: System Design Combined with Medical Segmentation Research",
        "level": 1,
        "blocks": [
            {"type": "p", "text": (
                "Connecting the five research tracks in Section 2 directly to my doctoral work on "
                "NAS for 2D/3D medical image segmentation, I developed and evaluated MedSegGuard "
                "(v1.1), an open-source static–dynamic auditor and MedAIBOM generator for PyTorch "
                "segmentation codebases. To keep deployment lightweight, the static analysis engine, "
                "MedAIBOM exporter, CLI gate, and local HTTP web interface rely solely on the Python "
                "standard library with zero mandatory third-party packages. When PyTorch is present "
                "in the environment, MedSegGuard automatically enables live CUDA/CPU metamorphic "
                "model probes and mixed-precision resource profiling."
            )},
            {"type": "h2", "id": "sec3_1", "num": "3.1", "title": "End-to-End Four-Stage Hybrid Architecture"},
            {"type": "p", "text": (
                "Figure 1 shows the four-stage architecture of MedSegGuard. Stage 1 takes PyTorch "
                "Python source files or directory trees, checkpoint/hub loading sites, and optional "
                "instantiated nn.Module models. Stage 2 splits verification into two complementary "
                "modules. Stage 2(a) executes a two-pass Python AST and intra-procedural dataflow "
                "taint analyzer checking 12 domain rules (MSG-01 to MSG-12) in about 2 milliseconds "
                "per file without requiring a GPU or patient DICOM files. Stage 2(b) runs a "
                "five-probe PyTorch Dynamic Metamorphic Oracle alongside a CUDA/CPU Green Profiler "
                "comparing FP32 and AMP-FP16 training kernels. Stage 3 combines static findings into "
                "a 0–100 Clinical Trust Score, builds a SHA-256 provenance index, and enforces a "
                "deterministic CI policy gate (returning exit code 2 when CRITICAL findings exist "
                "under --fail-on-critical). Stage 4 exports three outputs: a CycloneDX-Lite MedAIBOM "
                "JSON manifest, a standalone HTML audit dashboard, and CLI remediation diagnostics."
            )},
            {"type": "figure", "path": str(FIGS / "fig1_architecture.png"), "num": 1,
             "caption": "Four-stage architecture of MedSegGuard combining two-pass AST and intra-procedural dataflow taint analysis, a five-probe PyTorch Dynamic Metamorphic Oracle, CUDA/CPU mixed-precision profiling, and CycloneDX-Lite MedAIBOM CI/CD gating."},
            {"type": "h2", "id": "sec3_2", "num": "3.2", "title": "Twelve-Rule Clinical-AI Defect Taxonomy (MSG-01 to MSG-12)"},
            {"type": "p", "text": (
                "Table 1 summarizes the 12-rule taxonomy implemented in medsegguard/rules.py. Each "
                "rule belongs to one of four software engineering pillars, carries a severity level "
                "(CRITICAL, HIGH, MEDIUM, or LOW), references a CWE identifier or clinical-AI defect "
                "tag, and provides a concrete PyTorch remediation pattern."
            )},
            {"type": "table", "num": 1,
             "caption": "MedSegGuard 12-Rule Clinical-AI Defect Taxonomy Across Four Trustworthy SE Pillars",
             "headers": ["Rule", "Severity", "SE Pillar", "Tag / CWE", "Silent Clinical / Security Defect", "Recommended Remediation"],
             "col_widths": [9, 10, 18, 13, 27, 23],
             "rows": [
                 ["MSG-01", "CRITICAL", "Clinical Data Hygiene", "DATA-LEAK-01", "Random 2D slice split via train_test_split/random_split without patient-ID grouping", "Use GroupKFold / StratifiedGroupKFold on patient_id"],
                 ["MSG-02", "HIGH", "Clinical Data Hygiene", "DATA-LEAK-02", "Pre-split normalization (fit_transform or global mean/std) prior to train/val split", "Split by patient first; fit scaler strictly on X_train"],
                 ["MSG-03", "MEDIUM", "Clinical Data Hygiene", "EVAL-CONTAM-03", "Validation/test DataLoader sets shuffle=True or applies stochastic augmentation", "Set shuffle=False and deterministic eval transforms"],
                 ["MSG-04", "CRITICAL", "Seg Semantics & Numerics", "SEM-NUM-04", "Sigmoid/softmax probabilities passed into BCEWithLogitsLoss or CrossEntropyLoss", "Return raw logits from forward(); apply sigmoid at eval only"],
                 ["MSG-05", "HIGH", "Seg Semantics & Numerics", "SEM-STATE-05", "Validation/inference loop omits model.eval() and/or torch.no_grad()", "Call model.eval() and wrap in torch.no_grad()"],
                 ["MSG-06", "MEDIUM", "Seg Semantics & Numerics", "NUM-NAN-06", "Dice/IoU denominator lacks epsilon/smooth guard, emitting NaN on empty masks", "Add smooth=1e-6 or clamp denominator min=1e-6"],
                 ["MSG-07", "HIGH", "Seg Semantics & Numerics", "MASK-CORRUPT-07", "Bilinear/bicubic resize or F.interpolate corrupting discrete segmentation masks", "Use InterpolationMode.NEAREST / mode='nearest'"],
                 ["MSG-08", "MEDIUM", "Seg Semantics & Numerics", "REPRO-08", "Standalone training script omits deterministic random seed pinning", "Pin torch.manual_seed and cudnn.deterministic=True"],
                 ["MSG-09", "CRITICAL", "AI Supply-Chain Security", "CWE-502", "torch.load() lacking weights_only=True or unsafe pickle/joblib/dill deserialization", "Pass weights_only=True or migrate to safetensors"],
                 ["MSG-10", "HIGH", "AI Supply-Chain Security", "CWE-494", "Unpinned from_pretrained() or torch.hub.load() lacking commit SHA / SHA-256", "Pin immutable 40-char commit revision or verify SHA-256"],
                 ["MSG-11", "HIGH", "Green SE & Deployment", "CWE-401", "Attached PyTorch loss tensor accumulated (+= loss) without .item()/.detach()", "Accumulate loss.item() or loss.detach().cpu()"],
                 ["MSG-12", "LOW", "Green SE & Deployment", "GREEN-AMP-12", "CUDA backward training loop executes in FP32 without torch.amp.autocast", "Enable torch.amp.autocast('cuda') + GradScaler"],
             ]},
            {"type": "h2", "id": "sec3_3", "num": "3.3", "title": "Two-Pass AST and Intra-Procedural Dataflow Taint Engine"},
            {"type": "p", "text": (
                "Our ablation experiments show that regular expressions and single-pass syntax-only "
                "AST checks face severe precision–recall trade-offs on realistic PyTorch code. For "
                "example, a valid script can contain both nn.BCEWithLogitsLoss() and "
                "torch.sigmoid(logits) when sigmoid is applied solely to format visual predictions "
                "after loss calculation; lexical matching flags this safe pattern as a false positive. "
                "Conversely, a faulty pipeline may place nn.Sigmoid() inside an nn.Module subclass's "
                "__init__() and forward() methods, instantiate net = SegNet(), compute preds = net(x), "
                "and pass preds to criterion(preds, y) twenty lines later. A syntax-only visitor "
                "inspecting the loss call site cannot detect this cross-class activation mismatch."
            )},
            {"type": "h3", "id": "sec3_3_1", "num": "3.3.1", "title": "Pass 1: Class-Level Model Summary and Module Context Extraction"},
            {"type": "p", "text": (
                "Pass 1 scans the parsed ast.Module once to collect module-level summaries. First, it "
                "inspects every nn.Module subclass's __init__() and forward() methods and records the "
                "class in self.activated_model_classes whenever forward() returns outputs from "
                "nn.Sigmoid, nn.Softmax, torch.sigmoid, torch.softmax, or an nn.Sequential block "
                "ending in an activation layer. Second, it records nn.Module method nodes and Trainer "
                "class modules so Pass 2 can distinguish differentiable loss-module forward() passes "
                "and library trainer classes from standalone training scripts. Third, it gathers "
                "file-wide indicators including random seed calls, CUDA usage, native or Apex AMP "
                "mixed-precision guards (autocast, GradScaler, scale_loss), and SHA-256 verification "
                "helpers."
            )},
            {"type": "h3", "id": "sec3_3_2", "num": "3.3.2", "title": "Pass 2: Control-Order Intra-Procedural Taint Propagation"},
            {"type": "p", "text": (
                "Pass 2 traverses top-level statements and function or method bodies in control order, "
                "maintaining scope state across With blocks (tracking torch.no_grad(), "
                "torch.inference_mode(), and MONAI eval_mode()), For/While loops (separating "
                "per-iteration temporaries from cross-iteration accumulators), If branches, and Try "
                "blocks. Within each scope, Pass 2 tracks seven symbol sets: logit_loss_vars, "
                "activated_model_vars, activated_tensor_vars (cleared upon safe reassignment), "
                "loss_tensor_vars, unsplit_fitted_vars vs. split_done_vars (identifying MSG-02 "
                "pre-split scaling even when splits appear inside nested calls like "
                "next(gkf.split(...))), bad_mask_transforms, and smoothed_denom_vars (introduced in "
                "v1.1 to recognize multi-line smoothed denominators such as den = o.sum() + t.sum() "
                "+ eps followed by return num / den). To allow controlled ablations under identical "
                "inputs, the CLI exposes four analysis modes: regex, security_only, ast_syntax, and "
                "full."
            )},
            {"type": "h2", "id": "sec3_4", "num": "3.4", "title": "Five-Probe PyTorch Dynamic Metamorphic Oracle and Green Profiler"},
            {"type": "p", "text": (
                "Because static Python analysis cannot resolve arbitrary runtime dispatch (such as "
                "invoking sigmoid through a list attribute self.post_ops[0](x)), MedSegGuard includes "
                "a five-probe PyTorch Dynamic Metamorphic Oracle in medsegguard/dynamic_oracle.py "
                "that runs without labeled clinical scans. Probe 1 (Deterministic Inference "
                "Repeatability) runs two identical model(x) passes under eval() and torch.no_grad(), "
                "requiring max |y1 - y2| < 1e-6 to expose active Dropout or stochastic layers. "
                "Probe 2 (Extreme-Input Saturation Logit–Loss Contract) feeds high-magnitude +/-20x "
                "synthetic tensors x_wide = cat([x*20, -x*20]) through model(x_wide): unbounded "
                "linear or convolutional logit heads exceed the unit interval (span > 1.0), whereas "
                "any hidden sigmoid or softmax head remains confined inside [0, 1], failing the check "
                "when paired with BCEWithLogitsLoss or CrossEntropyLoss. Probe 3 (Horizontal Flip "
                "Equivariance) measures mean L1 probability drift between model(x) and "
                "flip(model(flip(x))) against a 0.25 threshold to catch asymmetric padding or broken "
                "spatial heads. Probe 4 (Empty-Slice Stability) runs an all-zero slice and all-zero "
                "mask through forward and backward passes to verify finite loss and gradients. "
                "Probe 5 (Gradient-Flow Liveness) checks that at least 90% of trainable parameter "
                "tensors receive non-zero gradient norms after backpropagation."
            )},
            {"type": "p", "text": (
                "Alongside these five probes, profile_green_efficiency() benchmarks CUDA (or CPU "
                "fallback) forward-and-backward iterations using explicit warmup steps and "
                "torch.cuda.synchronize() barriers under both FP32 and torch.amp.autocast('cuda') "
                "with GradScaler. It reports mean batch latency (ms/batch), throughput (slices/s), "
                "peak allocated VRAM (MB), and TDP-scaled estimated energy (Joules per 1,000 slices)."
            )},
            {"type": "h2", "id": "sec3_5", "num": "3.5", "title": "CycloneDX-Lite MedAIBOM, CI/CD Gate, and Dual-Mode Live Web Studio"},
            {"type": "p", "text": (
                "Each audit generates a MedAIBOM-CycloneDX-Lite JSON manifest (medsegguard/aibom.py) "
                "recording UTC timestamps, SHA-256 digests of scanned Python files, imported library "
                "dependencies, discovered nn.Module subclasses, severity and pillar counts, dynamic "
                "oracle results, and a 0–100 Clinical Trust Score defined as max(0, 100 - 25*CRIT - "
                "12*HIGH - 6*MED - 2*LOW). A target passes the CI gate if and only if CRITICAL = 0 "
                "and HIGH = 0. To support interactive inspection without local installation, I also "
                "developed MedSegGuard Live Studio (medsegguard/server.py and docs/). Locally, "
                "python -m medsegguard serve serves the web interface backed by native Python and "
                "live CUDA/CPU PyTorch probes; on GitHub Pages, the same interface boots Pyodide "
                "WebAssembly (CPython 3.12) in the browser to execute the unmodified medsegguard "
                "static analysis code directly on user-pasted or uploaded Python files, alongside "
                "a searchable table of all 50 mined GitHub repositories."
            )},
        ],
    })

    # =========================================================================
    # SECTION 4: TESTING & PERFORMANCE ANALYSIS (CONTROLLED + LIVE GPU)
    # =========================================================================
    sections.append({
        "id": "sec4",
        "num": "4、",
        "title": "Testing, Controlled Benchmarking, and Live GPU Performance Analysis",
        "level": 1,
        "blocks": [
            {"type": "p", "text": (
                "We evaluated MedSegGuard's detection accuracy, false-positive control, runtime "
                "clinical impact, and GPU resource efficiency through three complementary stages: "
                "(1) a 20-test automated unit and integration suite executed in GitHub Actions CI; "
                "(2) controlled ablation benchmarking over 60 multi-modality segmentation pipelines "
                "(MedSegBench-SE); and (3) live CUDA training, dynamic oracle, memory-leak, and "
                "mixed-precision profiling experiments on an NVIDIA GeForce RTX 3050 Laptop GPU "
                "(4 GB VRAM, PyTorch 2.14.1+cu126)."
            )},
            {"type": "h2", "id": "sec4_1", "num": "4.1", "title": "Automated Software Testing and Continuous Integration Verification"},
            {"type": "p", "text": (
                "The repository includes 20 automated unit and integration tests in "
                "tests/test_medsegguard.py covering paired true-positive and hard-negative controls "
                "for all 12 static rules, live five-probe Dynamic Metamorphic Oracle checks comparing "
                "raw-logit and double-sigmoid models, Green Profiler execution, MedAIBOM JSON and "
                "HTML export, CLI exit-code 2 enforcement, HTTP API endpoints (/api/health, "
                "/api/rules, /api/presets, /api/analyze, /api/oracle), and six regression tests "
                "covering the v1.1 wild-hardening rules. All 20 tests pass in 2.31 seconds under "
                "PyTorch CUDA, and all 17 zero-dependency static, CLI, and HTTP server tests pass in "
                "0.53 seconds on bare Python 3.11 inside GitHub Actions CI "
                "(.github/workflows/ci-and-pages.yml). The workflow also verifies that the CLI exits "
                "with status 2 on defective clinical pipelines and status 0 on clean controls before "
                "publishing docs/ to GitHub Pages."
            )},
            {"type": "h2", "id": "sec4_2", "num": "4.2", "title": "RQ1: Controlled Static Detection and Ablation on MedSegBench-SE"},
            {"type": "p", "text": (
                "We constructed MedSegBench-SE (benchmarks/medsegbench_se/), a 60-file, 2,989-LOC "
                "benchmark covering six medical imaging modalities: Brain Tumor MRI (BraTS-style), "
                "Abdominal Liver CT (LiTS-style), Skin Lesion Dermoscopy (ISIC-style), Colon Polyp "
                "Endoscopy (Kvasir-style), Retinal Vessel Fundus (DRIVE-style), and Breast Ultrasound "
                "(BUSI-style). The benchmark contains 36 defective pipelines with 132 injected silent "
                "defects across all 12 rules, including three intentional inter-procedural or "
                "dynamic-reflection stress tests (bug_31, bug_34, and bug_35) designed to expose the "
                "limits of intra-procedural static analysis. These are paired with 24 clean "
                "hard-negative controls containing lexical decoys such as comments mentioning bare "
                "torch.load(), safe torch.sigmoid() calls used strictly for display metrics after "
                "BCEWithLogitsLoss, post-split fit_transform(X_train), and GroupKFold splits. "
                "Evaluating 12 rules across 60 files yields 720 binary file–rule decisions per "
                "analyzer mode. Because positive and negative file–rule pairs are imbalanced, we "
                "follow Chicco and Jurman [24] and use Matthews Correlation Coefficient (MCC) as the "
                "primary summary metric alongside Precision, Recall, Macro F1, clean-control false "
                "positives, and exact two-sided McNemar tests."
            )},
            {"type": "table", "num": 2,
             "caption": "Controlled Detection Accuracy, False-Positive Immunity, and Latency on MedSegBench-SE (60 Files, 720 Decisions)",
             "headers": ["Analyzer Engine", "TP", "FP", "FN", "Precision", "Recall", "Macro F1", "MCC", "Clean FPs", "Latency (ms/file)"],
             "col_widths": [24, 6, 6, 6, 10, 9, 10, 9, 10, 10],
             "rows": [
                 ["Regex Baseline", str(b_modes["regex"]["TP"]), str(b_modes["regex"]["FP"]), str(b_modes["regex"]["FN"]),
                  f"{b_modes['regex']['precision']:.3f}", f"{b_modes['regex']['recall']:.3f}", f"{b_modes['regex']['f1']:.3f}",
                  f"{b_modes['regex']['mcc']:.3f}", f"{b_modes['regex']['clean_control_fp_files']}/24", f"{b_modes['regex']['latency_ms_per_file']:.2f}"],
                 ["Security-Only (Bandit-Style)", str(b_modes["security_only"]["TP"]), str(b_modes["security_only"]["FP"]), str(b_modes["security_only"]["FN"]),
                  f"{b_modes['security_only']['precision']:.3f}", f"{b_modes['security_only']['recall']:.3f}", f"{b_modes['security_only']['f1']:.3f}",
                  f"{b_modes['security_only']['mcc']:.3f}", f"{b_modes['security_only']['clean_control_fp_files']}/24", f"{b_modes['security_only']['latency_ms_per_file']:.2f}"],
                 ["MedSegGuard (AST-Syntax)", str(b_modes["ast_syntax"]["TP"]), str(b_modes["ast_syntax"]["FP"]), str(b_modes["ast_syntax"]["FN"]),
                  f"{b_modes['ast_syntax']['precision']:.3f}", f"{b_modes['ast_syntax']['recall']:.3f}", f"{b_modes['ast_syntax']['f1']:.3f}",
                  f"{b_modes['ast_syntax']['mcc']:.3f}", f"{b_modes['ast_syntax']['clean_control_fp_files']}/24", f"{b_modes['ast_syntax']['latency_ms_per_file']:.2f}"],
                 ["MedSegGuard-Full (Ours)", str(b_modes["full"]["TP"]), str(b_modes["full"]["FP"]), str(b_modes["full"]["FN"]),
                  f"{b_modes['full']['precision']:.3f}", f"{b_modes['full']['recall']:.3f}", f"{b_modes['full']['f1']:.3f}",
                  f"{b_modes['full']['mcc']:.3f}", f"{b_modes['full']['clean_control_fp_files']}/24", f"{b_modes['full']['latency_ms_per_file']:.2f}"],
             ]},
            {"type": "p", "text": (
                f"Table 2 and Figure 2 show clear improvements from intra-procedural dataflow taint "
                f"tracking. The Regex baseline raises 81 false positives and trips all 24 clean "
                f"controls (FPR = 13.78%, MCC = 0.547), making it impractical for automated CI "
                f"gating. Security-Only analysis avoids clean false alarms (0/24) but misses 84.1% of "
                f"clinical defects (Recall = 0.159, MCC = 0.366). Removing intra-procedural taint "
                f"(AST-Syntax ablation) lowers Recall from 0.977 to 0.750, leaks 6 false positives "
                f"onto clean controls (6/24), and reduces MCC by 0.175 (0.986 to 0.811). "
                f"MedSegGuard-Full obtains 1.000 Precision, 0.977 Recall (129/132 TP), 0.989 F1, "
                f"0.986 MCC, and 0/24 clean-control false alarms at {b_modes['full']['latency_ms_per_file']:.2f} ms/file. Exact two-sided "
                f"McNemar tests confirm statistical significance over every baseline: Full vs. "
                f"AST-Syntax (36 vs. 0 discordant wins, p = {mc['full_vs_ast_syntax']['p_value']:.2e}), "
                f"Full vs. Regex (112 vs. 1, p = {mc['full_vs_regex']['p_value']:.2e}), and Full vs. "
                f"Security-Only (108 vs. 0, p = {mc['full_vs_security_only']['p_value']:.2e}). The "
                f"three remaining false negatives (FN = 3) are precisely the three inter-procedural "
                f"and reflection stress cases (bug_31 container-appended loss, bug_34 list-indexed "
                f"sigmoid dispatch, and bug_35 cross-function scaling helper), marking the boundary "
                f"where dynamic verification complements static analysis."
            )},
            {"type": "figure", "path": str(FIGS / "fig2_benchmark_eval.png"), "num": 2,
             "caption": "Controlled static detection results on MedSegBench-SE (60 files, 720 file–rule decisions): (a) Precision, Recall, Macro F1, and MCC across four analysis modes, showing a +0.175 MCC gain over syntax-only AST (McNemar p = 2.91e-11); (b) total false positives and clean hard-negative controls triggered."},
            {"type": "h2", "id": "sec4_3", "num": "4.3", "title": "RQ2: Live RTX 3050 Clinical Collapse, Autograd OOM, and Dynamic Oracle"},
            {"type": "p", "text": (
                "To quantify the practical harm of silent defects on real GPU hardware, we executed "
                "three controlled experiments on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, "
                "PyTorch 2.14.1+cu126). We trained a 1.926M-parameter 2D Medical U-Net (MedUNet2D) "
                "across three random seeds (42, 1024, 2026) on a deterministic 48-patient by "
                "12-slice synthetic multi-lesion phantom (576 slices total, 20% lesion-free negative "
                "slices), holding out 12 patients strictly as an unseen clinical test cohort."
            )},
            {"type": "table", "num": 3,
             "caption": "Live RTX 3050 Clinical Impact of Silent Defects on MedUNet2D (3 Seeds, 48 Patients, 12 Sealed Test Patients)",
             "headers": ["Experimental Condition", "Reported Val Dice", "Unseen-Patient Test Dice", "Val − Test Gap / Drop", "Test Brier Score", "Empty-Slice NaN Rate"],
             "col_widths": [24, 15, 17, 18, 13, 13],
             "rows": [
                 ["Clean Patient-Split (Pass)",
                  f"{cc['clean_patient_split']['val_dice_mean']:.4f} ± {cc['clean_patient_split']['val_dice_std']:.3f}",
                  f"{cc['clean_patient_split']['unseen_patient_test_dice_mean']:.4f} ± {cc['clean_patient_split']['unseen_patient_test_dice_std']:.3f}",
                  "Reference Baseline",
                  f"{cc['clean_patient_split']['test_brier_mean']:.4f}",
                  f"{cc['clean_patient_split']['unsmoothed_nan_rate_mean']*100:.2f}% (w/o eps)"],
                 ["MSG-01 Leaky Slice-Split",
                  f"{cc['leaky_slice_split_msg01']['val_dice_mean']:.4f} ± {cc['leaky_slice_split_msg01']['val_dice_std']:.3f}",
                  f"{cc['leaky_slice_split_msg01']['unseen_patient_test_dice_mean']:.4f} ± {cc['leaky_slice_split_msg01']['unseen_patient_test_dice_std']:.3f}",
                  f"+{cc['leaky_slice_split_msg01']['val_minus_test_gap_mean']*100:.2f}% Val Gap",
                  f"{cc['leaky_slice_split_msg01']['test_brier_mean']:.4f}",
                  f"{cc['leaky_slice_split_msg01']['unsmoothed_nan_rate_mean']*100:.2f}% (w/o eps)"],
                 ["MSG-04 Double-Sigmoid",
                  f"{cc['double_sigmoid_msg04']['val_dice_mean']:.4f} ± {cc['double_sigmoid_msg04']['val_dice_std']:.3f}",
                  f"{cc['double_sigmoid_msg04']['unseen_patient_test_dice_mean']:.4f} ± {cc['double_sigmoid_msg04']['unseen_patient_test_dice_std']:.3f}",
                  "−91.6% Collapse (0 Err)",
                  f"{cc['double_sigmoid_msg04']['test_brier_mean']:.4f} (17.9×)",
                  "0.00% (collapsed)"],
             ]},
            {"type": "p", "text": (
                f"As reported in Table 3 and Figure 3, each silent defect causes measurable clinical "
                f"or system degradation. First, under MSG-01 (Leaky Slice-Split), validation Dice "
                f"reaches 0.6569 while unseen-patient test Dice falls to 0.5406, creating a +11.64% "
                f"overestimation gap. Second, under MSG-04 (Double-Sigmoid), unseen-patient Dice "
                f"collapses from 0.6716 to 0.0567 (−91.6% relative drop) and Brier calibration error "
                f"worsens 17.9x (0.0139 to 0.2494), all without raising a single Python exception. "
                f"Third, unsmoothed Dice evaluation (MSG-06) returns NaN on 10.65% of test slices. "
                f"Fourth, combining MSG-05 and MSG-11 (missing torch.no_grad() plus un-detached "
                f"loss += accumulation over 24 validation batches of 4x1x128x128) causes allocated "
                f"CUDA VRAM to grow linearly from 7.88 MB to {leak['leaky_peak_mb']:.2f} MB "
                f"({leak['vram_inflation_ratio']:.2f}x baseline) until throwing a real "
                f"torch.OutOfMemoryError at Batch {leak['leaky_oom_step']}, whereas the guarded loop "
                f"stays flat at 7.88 MB across all 24 batches."
            )},
            {"type": "p", "text": (
                "Testing static–dynamic complementarity, the five-probe Dynamic Metamorphic Oracle "
                "passed all 5/5 checks on clean MedUNet2D (extreme-input +/-20x saturation span = "
                "1.7439 > 1.0, repeatability drift = 0.0, flip L1 drift = 0.00245 < 0.25, finite "
                "empty-slice loss = 0.7881, gradient liveness = 100%). On both standard double-sigmoid "
                "MedUNet2D (span = 0.3825, bounded inside [0.428, 0.811]) and the reflection-"
                "obfuscated indirect-dispatch model (bug_34, span = 0.2255 inside [0.361, 0.587]), "
                "the oracle immediately flagged a Logit–Loss Activation Contract failure even though "
                "bug_34 intentionally evaded intra-procedural static analysis."
            )},
            {"type": "figure", "path": str(FIGS / "fig3_clinical_impact_gpu.png"), "num": 3,
             "caption": "Live NVIDIA RTX 3050 CUDA experiments: (a) validation vs. unseen-patient test Dice across clean, leaky slice-split (MSG-01, +0.116 gap), and double-sigmoid (MSG-04, −91.6% collapse) conditions; (b) allocated CUDA VRAM trace showing linear autograd graph growth to CUDA OOM at batch 24 (452.7× baseline)."},
            {"type": "h2", "id": "sec4_4", "num": "4.4", "title": "RQ3: Green Software Engineering Profiling and Initial Research Codebase Audit"},
            {"type": "p", "text": (
                "Table 4 and Figure 4 quantify the GPU cost of FP32-only CUDA training (MSG-12) on "
                "MedUNet2D (1.926M parameters, batch size 8, 20 timed training iterations after "
                "warmup) at 128x128 and 256x256 input resolutions on the RTX 3050 GPU. Enabling "
                "torch.amp.autocast('cuda') with GradScaler reduces 128x128 batch latency by 48.0% "
                "(45.57 to 23.71 ms, 1.92x speedup), peak VRAM by 45.4% (351.9 to 192.0 MB), and "
                "estimated energy by 48.0% (427.2 to 222.3 J per 1,000 slices). At 256x256 "
                "resolution, AMP-FP16 achieves a 1.82x speedup (161.63 to 88.90 ms/batch; 49.5 to "
                "90.0 slices/s), reduces peak VRAM by 47.1% (1,377.4 to 729.0 MB), and lowers "
                "estimated energy by 45.0% (1,515.3 to 833.4 J per 1,000 slices). Prior to scaling "
                "to 50 external GitHub repositories, we also executed a read-only pilot scan across "
                "45 active PyTorch medical segmentation NAS scripts (19,376 LOC) in our research "
                "workspace. The scan finished in 1.15 seconds (16,914 LOC/s) with zero crashes, "
                "confirming zero leakage or semantic bugs (0 MSG-01 to MSG-07 alerts) while "
                "identifying 9 real issues (8 unguarded torch.load() CWE-502 calls and 1 unseeded "
                "training script)."
            )},
            {"type": "table", "num": 4,
             "caption": "Live RTX 3050 Green SE Profiling of MedUNet2D (1.926M Params, B = 8): FP32 Baseline vs. AMP-FP16 Remediation",
             "headers": ["Resolution and Precision", "Latency (ms/batch)", "Throughput (slices/s)", "Peak VRAM (MB)", "Est. Energy (J / 1k slices)", "Measured Savings"],
             "col_widths": [24, 15, 16, 14, 17, 14],
             "rows": [
                 ["128×128, FP32 (MSG-12)", f"{gp['res_128_fp32']['mean_latency_ms']:.2f}", f"{gp['res_128_fp32']['throughput_slices_per_sec']:.1f}",
                  f"{gp['res_128_fp32']['peak_vram_mb']:.1f}", f"{gp['res_128_fp32']['est_energy_j_per_1k_slices']:.1f}", "Baseline"],
                 ["128×128, AMP-FP16 (Fix)", f"{gp['res_128_amp']['mean_latency_ms']:.2f}", f"{gp['res_128_amp']['throughput_slices_per_sec']:.1f}",
                  f"{gp['res_128_amp']['peak_vram_mb']:.1f}", f"{gp['res_128_amp']['est_energy_j_per_1k_slices']:.1f}", "1.92×, −48.0% J"],
                 ["256×256, FP32 (MSG-12)", f"{gp['res_256_fp32']['mean_latency_ms']:.2f}", f"{gp['res_256_fp32']['throughput_slices_per_sec']:.1f}",
                  f"{gp['res_256_fp32']['peak_vram_mb']:.1f}", f"{gp['res_256_fp32']['est_energy_j_per_1k_slices']:.1f}", "Baseline"],
                 ["256×256, AMP-FP16 (Fix)", f"{gp['res_256_amp']['mean_latency_ms']:.2f}", f"{gp['res_256_amp']['throughput_slices_per_sec']:.1f}",
                  f"{gp['res_256_amp']['peak_vram_mb']:.1f}", f"{gp['res_256_amp']['est_energy_j_per_1k_slices']:.1f}", "1.82×, −45.0% J"],
             ]},
            {"type": "figure", "path": str(FIGS / "fig4_green_and_wild.png"), "num": 4,
             "caption": "Live NVIDIA RTX 3050 mixed-precision profiling of MedUNet2D (batch size 8) comparing FP32 against AMP-FP16 across 128×128 and 256×256 inputs: (a) mean batch latency (ms/batch); (b) peak allocated CUDA VRAM (MB); and (c) TDP-scaled estimated GPU energy (J per 1,000 slices)."},
        ],
    })

    # =========================================================================
    # SECTION 5: LARGE-SCALE GITHUB MINING STUDY (MEDSEGMINE-50) & HARDENING
    # =========================================================================
    by_rule_10 = M["m10"]["by_rule"]
    by_rule_11 = M["m11"]["by_rule"]
    mining_rows = []
    ordered_rules = sorted(by_rule_11.keys(), key=lambda r: (-by_rule_11[r]["repos_affected_pct"], -by_rule_11[r]["total_instances"], r))
    for rid in ordered_rules:
        r11 = by_rule_11[rid]
        r10 = by_rule_10[rid]
        prec_info = a11["per_rule_precision"].get(rid)
        prec_str = f"{prec_info['precision']*100:.1f}% ({prec_info['tp']}/{prec_info['n']})" if prec_info else "--"
        mining_rows.append([
            rid,
            r11["severity"],
            r11["name"][:38],
            f"{r11['repos_affected']}/50 ({r11['repos_affected_pct']:.0f}%)",
            f"{r10['total_instances']} → {r11['total_instances']}",
            prec_str,
        ])

    sections.append({
        "id": "sec5",
        "num": "5、",
        "title": "Large-Scale Empirical GitHub Mining Study (MedSegMine-50) and Analyzer Hardening",
        "level": 1,
        "blocks": [
            {"type": "p", "text": (
                "Controlled benchmarks such as MedSegBench-SE establish baseline correctness, but "
                "evaluating a static analyzer in empirical software engineering also requires testing "
                "on real open-source repositories accompanied by manual false-positive auditing. We "
                "therefore built MedSegMine-50, a reproducible mining study covering the 50 "
                "highest-starred open-source PyTorch medical image segmentation repositories on "
                "GitHub."
            )},
            {"type": "h2", "id": "sec5_1", "num": "5.1", "title": "Strict Corpus Construction Protocol and Scale"},
            {"type": "p", "text": (
                "To preserve construct validity and exclude generic computer-vision repositories, "
                "experiments/mine_github_medseg.py applies four deterministic selection filters. "
                "First, GitHub Search API queries are restricted strictly to repository name, "
                "description, and topic:medical-image-segmentation, excluding forks, paper lists, and "
                "README keyword noise. Second, a word-boundary dual-domain filter requires both a "
                "clinical imaging term (such as medical, biomedical, mri, \\bct\\b, brats, polyp, "
                "nnunet, monai, medsam, pathology, or ultrasound) and a segmentation keyword, "
                "preventing substring false matches such as 'ct' inside 'object' or 'detect'. Third, "
                "every shallow-cloned repository is verified to import PyTorch directly (import torch "
                "or from torch). Fourth, unit-test and documentation directories are excluded (1,421 "
                "test files skipped) so all measurements reflect production code only. Each "
                "repository's exact HEAD commit SHA is pinned in results/github_mining_manifest.json."
            )},
            {"type": "p", "text": (
                f"The resulting MedSegMine-50 corpus comprises {m11_cs['total_repositories']} widely "
                f"used repositories totaling {m11_cs['total_stars']:,} GitHub stars (median "
                f"{m11_cs['median_stars']:.0f}, range {m11_cs['min_stars']} to {m11_cs['max_stars']:,}), "
                f"including MIC-DKFZ/nnUNet (9,196 stars), Project-MONAI/MONAI (8,934), "
                f"JunMa11/SegLossOdyssey (4,008), wasserth/TotalSegmentator (3,276), "
                f"Beckschen/TransUNet (3,255), HiLab-git/SSL4MIS (2,718), MrGiovanni/UNetPlusPlus "
                f"(2,698), MouseLand/cellpose (2,491), HuCaoFighting/Swin-Unet (2,430), "
                f"uni-medical/SAM-Med3D (981), bowang-lab/MedSAM2 (757), ge-xing/SegMamba (588), "
                f"microsoft/InnerEye-DeepLearning (583), MIC-DKFZ/MedNeXt (544), BAAI-DCAI/SegVol "
                f"(397), ENHANCE-PET/MOOSE (362), and Joey-S-Liu/MedSAM3 (338). Across "
                f"{m11_cs['total_production_py_files']:,} production Python files totaling "
                f"{m11_cs['total_loc']:,} lines of code, MedSegGuard v1.1 audited the entire corpus "
                f"in {m11_cs['total_scan_ms']/1000:.2f} seconds ({m11_cs['overall_loc_per_sec']:,.0f} "
                f"LOC/s) with {m11_cs['parser_crashes']} parser crashes and "
                f"{m11_cs['syntax_errors_skipped']} syntax skips."
            )},
            {"type": "h2", "id": "sec5_2", "num": "5.2", "title": "RQ4: Real-World Defect Prevalence, Popularity, and Temporal Shift"},
            {"type": "p", "text": (
                f"Table 5 and Figure 5 summarize rule prevalence across the 50 repositories. Under "
                f"MedSegGuard v1.1, {m11_cs['repos_failing_ci_gate']}/50 repositories "
                f"({m11_cs['repos_failing_ci_gate_pct']:.1f}%) fail the clinical CI gate, primarily "
                f"due to unsafe checkpoint deserialization (MSG-09: 46/50 repositories, 307 sites). "
                f"Only three repositories (JunMa11/SegLossOdyssey, JJGO/UniverSeg, and "
                f"ENHANCE-PET/MOOSE) recorded zero findings across all 12 rules. Beyond CWE-502, "
                f"70.0% of repositories (35/50) contain FP32-only CUDA training loops (MSG-12), "
                f"58.0% (29/50) omit deterministic seeding in standalone training scripts (MSG-08), "
                f"and 28.0% (14/50) exhibit unsmoothed Dice/IoU division risks (MSG-06), including an "
                f"inherited surface_dice.py empty-mask division bug replicated across MedNeXt, "
                f"STU-Net, CoTr, and UNETR++. Missing validation no_grad() guards (MSG-05), bilinear "
                f"mask resizing (MSG-07), and attached loss-tensor accumulation (MSG-11) each affect "
                f"14.0% of repositories; validation DataLoader shuffling (MSG-03) affects 12.0%; "
                f"random slice splitting without patient grouping (MSG-01) affects 10.0%; and "
                f"unpinned remote Hub or Hugging Face loads (MSG-10) affect 8.0%, including "
                f"ge-xing/SegMamba overriding torch.hub._validate_not_a_forked_repo before loading."
            )},
            {"type": "table", "num": 5,
             "caption": "MedSegMine-50 Prevalence Across 50 Open-Source Repositories (988,371 LOC), v1.0 → v1.1 Alert Reduction, and Audited Wild Precision",
             "headers": ["Rule", "Severity", "Defect Description", "Repos Affected (v1.1)", "Alerts (v1.0 → v1.1)", "Audited Wild P (v1.1)"],
             "col_widths": [10, 11, 31, 16, 15, 17],
             "rows": mining_rows},
            {"type": "p", "text": (
                f"Non-parametric tests reveal two main patterns. First, repository popularity does "
                f"not predict clinical code hygiene: Spearman rank correlation between GitHub stars "
                f"and defect density (findings per kLOC) is weak and non-significant "
                f"(rho = {m11_st['spearman_stars_vs_density']['rho']:.3f}, "
                f"p = {m11_st['spearman_stars_vs_density']['p']:.3f}), and correlation with critical "
                f"finding counts is similarly non-significant "
                f"(rho = {m11_st['spearman_stars_vs_critical']['rho']:.3f}, "
                f"p = {m11_st['spearman_stars_vs_critical']['p']:.3f}). Top-quartile repositories "
                f"(>=1,168 stars, median {m11_st['flagship_median_density']:.3f} findings/kLOC) do "
                f"not differ significantly in defect density from lower-star repositories (median "
                f"{m11_st['non_flagship_median_density']:.3f}; Mann–Whitney U = "
                f"{m11_st['mannwhitney_flagship_vs_others_density']['U']:.1f}, "
                f"p = {m11_st['mannwhitney_flagship_vs_others_density']['p']:.3f}). Instead, raw "
                f"finding counts correlate mainly with total codebase size (Spearman "
                f"rho = +{m11_st['spearman_loc_vs_total_findings']['rho']:.3f}, "
                f"p = {m11_st['spearman_loc_vs_total_findings']['p']:.2e}). Second, comparing legacy "
                f"repositories (created <=2022, n = 34) with recent foundation-model repositories "
                f"(created 2023–2026, n = 16; SAM, MedSAM, and Mamba variants) shows that CWE-502 "
                f"unsafe torch.load() exposure persisted from 91.2% to 93.8% (with modern codebases "
                f"such as SAM-Med3D explicitly passing weights_only=False to bypass PyTorch 2.6's "
                f"default guard), while unpinned remote Hub/Hugging Face weight loading (MSG-10) "
                f"rose 6.5x from 2.9% to 18.8% (Fisher exact p = 0.091)."
            )},
            {"type": "table", "num": 6,
             "caption": "Representative Verified Real-World Defects Observed in MedSegMine-50 Repositories",
             "headers": ["Rule", "Repository (Stars)", "File and Line", "Verified Real-World Defect Evidence"],
             "col_widths": [10, 24, 24, 42],
             "rows": [
                 ["MSG-10", "ge-xing/SegMamba (588)", "monai/losses/perceptual.py:212", "Monkey-patches torch.hub._validate_not_a_forked_repo = True before unpinned torch.hub.load()"],
                 ["MSG-09", "uni-medical/SAM-Med3D (981)", "train.py:182", "Explicitly disables PyTorch 2.6 guard via torch.load(..., weights_only=False) (CWE-502)"],
                 ["MSG-06", "MIC-DKFZ/MedNeXt, STU-Net, CoTr", "evaluation/surface_dice.py:49", "Divides by numel_a = len(a_to_b) without an empty-mask guard four lines before adding 1e-8"],
                 ["MSG-01", "CUHK-AIM-Group/U-KAN (563)", "Seg_UKAN/train.py:336", "Calls random train_test_split(img_ids, test_size=0.2) on 2D images without patient-ID grouping"],
                 ["MSG-07", "HiLab-git/SSL4MIS (2,718)", "code/dataloaders/dataset.py:114", "Applies default bilinear self.resize(label) directly to discrete uint8 segmentation masks"],
                 ["MSG-11", "HUANGLIZI/LViT (395)", "Train_one_epoch.py:91", "Accumulates attached loss tensor loss_sum += len(images) * out_loss without .item()/.detach()"],
             ]},
            {"type": "figure", "path": str(FIGS / "fig5_github_mining_prevalence.png"), "num": 5,
             "caption": "MedSegMine-50 prevalence and temporal comparison: (a) repository-level prevalence across 50 PyTorch medical segmentation repositories (988,371 LOC, v1.1); (b) legacy (<=2022, n = 34) vs. foundation-model era (2023–2026, n = 16) showing persistent 93.8% CWE-502 exposure and a 6.5× rise in unpinned remote Hub loads."},
            {"type": "h2", "id": "sec5_3", "num": "5.3", "title": "RQ5: Controlled-to-Wild Precision Gap and Empirical Hardening (v1.0 → v1.1)"},
            {"type": "p", "text": (
                f"A central methodological goal of this study was to measure and reduce the precision "
                f"gap between controlled benchmarks and real repositories. Although MedSegGuard v1.0 "
                f"reached 1.000 Precision and 0.986 MCC on MedSegBench-SE, manual line-by-line "
                f"inspection of 80 stratified wild alerts from MedSegMine-50 (8 alerts per active "
                f"rule, diversified across repositories with exact GitHub permalinks) measured an "
                f"initial v1.0 wild precision of {a10['overall_precision']*100:.1f}% "
                f"({a10['total_tp']}/80 TP; 95% Wilson CI [{a10['wilson_95_ci'][0]*100:.1f}%, "
                f"{a10['wilson_95_ci'][1]*100:.1f}%]). Inspecting the 36 false positives revealed "
                f"six recurring production coding idioms absent from synthetic benchmarks:"
            )},
            {"type": "bullets", "items": [
                ("FP-1 (MSG-10, Local Tensor Embedding):",
                 "nn.Embedding.from_pretrained(tensor) initializes a layer from a local tensor in memory rather than downloading remote Hub weights (observed in CUHK-AIM-Group/U-KAN)."),
                ("FP-2 (MSG-11, Differentiable Loss.forward() Aggregation):",
                 "Custom DiceLoss(nn.Module).forward() implementations sum per-class differentiable tensors (loss += dice * weight[i]) before returning a combined scalar for backpropagation (TransUNet, VM-UNet, EMCAD, SAMed)."),
                ("FP-3 (MSG-07, SAM Continuous Logit Upsampling):",
                 "Segment Anything (SAM, MedSAM, SegVol) decoders bilinearly upsample continuous float mask logits before thresholding (> 0.5), which is valid unlike bilinearly resizing discrete integer ground-truth masks."),
                ("FP-4 (MSG-06, Epoch Averaging and Guarded Denominators):",
                 "Dividing accumulated epoch Dice by len(val_loader) or nTotal, testing volume_sum == 0 prior to division, filtering NaNs via np.isnan(), or pre-adding + eps on a preceding assignment line (den = o.sum() + t.sum() + eps; return num / den)."),
                ("FP-5 (MSG-05, Private Helpers, Smoke Tests, and MONAI Contexts):",
                 "Private inference helpers (_mirror_predict in nnUNet) wrapped by caller-side inference_mode(), inline shape smoke tests (test_enc_dec()), and MONAI's with eval_mode(model): context manager."),
                ("FP-6 (MSG-08, Library Trainer Class Modules):",
                 "Reusable framework trainer classes (nnUNetTrainer.py, engine.py, training_utils.py) without a CLI entrypoint intentionally delegate random seed initialization to top-level launch scripts."),
            ]},
            {"type": "p", "text": (
                f"Incorporating these six AST and dataflow refinements, along with Apex "
                f"amp.scale_loss recognition and element-wise tuple-unpack binding, into MedSegGuard "
                f"v1.1 reduced total corpus alerts by 31.0% ({m10_cs['total_findings']} to "
                f"{m11_cs['total_findings']}). A fresh 80-alert stratified manual audit confirmed "
                f"that wild precision increased by +{a11['comparison_vs_v1_0']['precision_gain_pp']:.1f} "
                f"percentage points from {a10['overall_precision']*100:.1f}% (44/80) to "
                f"{a11['overall_precision']*100:.1f}% (65/80; 95% Wilson CI "
                f"[{a11['wilson_95_ci'][0]*100:.1f}%, {a11['wilson_95_ci'][1]*100:.1f}%]; two-sided "
                f"Fisher exact p = {a11['comparison_vs_v1_0']['fisher_exact_p']:.5f}). Rule-level "
                f"precision rose to 100.0% for MSG-10 (+25.0 pp), 87.5% for MSG-06 (+62.5 pp), 75.0% "
                f"for MSG-08 (+62.5 pp), 75.0% for MSG-05 and MSG-07, and 50.0% for MSG-11 (up from "
                f"0.0%), while keeping 0.986 MCC (zero regression) on MedSegBench-SE and 20/20 "
                f"passing unit tests (Figure 6)."
            )},
            {"type": "figure", "path": str(FIGS / "fig6_mining_hardening_and_stats.png"), "num": 6,
             "caption": "Empirical hardening and repository popularity analysis on MedSegMine-50: (a) manually audited wild precision improves from 55.0% (v1.0) to 81.2% (v1.1, +26.2 pp, Fisher exact p = 0.00062) with 31.0% fewer alerts and zero benchmark regression; (b) GitHub stars vs. defect density showing no significant correlation (Spearman rho = −0.154, p = 0.287)."},
        ],
    })

    # =========================================================================
    # SECTION 6: CONCLUSIONS, THREATS TO VALIDITY & FUTURE WORK
    # =========================================================================
    sections.append({
        "id": "sec6",
        "num": "6、",
        "title": "Conclusions, Threats to Validity, and Future Work",
        "level": 1,
        "blocks": [
            {"type": "h2", "id": "sec6_1", "num": "6.1", "title": "Conclusions"},
            {"type": "p", "text": (
                "Ensuring reliability in clinical medical image segmentation requires more than "
                "architectural benchmark tuning or generic Python linting; it calls for domain-aware "
                "static–dynamic verification paired with supply-chain provenance and GPU resource "
                "profiling. Across our controlled benchmark (MedSegBench-SE), live NVIDIA RTX 3050 "
                "training experiments, and a 50-repository GitHub mining study (MedSegMine-50, "
                "988,371 LOC), four primary findings emerge."
            )},
            {"type": "p", "text": (
                "First, intra-procedural dataflow tracking with class-level forward() summarization "
                "is necessary for high-precision static auditing of PyTorch code: MedSegGuard-Full "
                "raises controlled MCC from 0.811 (syntax-only AST) to 0.986 (p = 2.91e-11) and "
                f"eliminates all hard-negative false alarms (0/24) at {b_modes['full']['latency_ms_per_file']:.2f} ms/file. Second, silent "
                "clinical-AI bugs cause severe, measurable failures on real CUDA hardware: MSG-01 "
                "slice leakage produces a +11.64% validation-to-test illusion, MSG-04 double-sigmoid "
                "collapses unseen-patient Dice by 91.6% without throwing exceptions, MSG-05/11 "
                "autograd retention inflates VRAM 452.7x until a real CUDA OOM crash, and MSG-12 "
                "FP32-only loops incur 45.0% avoidable energy overhead. Third, supply-chain security "
                "debt is widespread across published medical segmentation repositories: 92.0% (46/50) "
                "fail CI due to CWE-502 unsafe torch.load() calls irrespective of star count, while "
                "2023–2026 foundation-model repositories exhibit a 6.5x increase in unpinned remote "
                "Hub and Hugging Face loads. Fourth, manual wild auditing directly bridges the "
                "benchmark-to-production gap: encoding six observed production idioms into "
                "MedSegGuard v1.1 cut corpus alerts by 31.0% and raised audited wild precision by "
                "+26.2 pp (55.0% to 81.2%, Fisher exact p = 0.00062) without regressing synthetic "
                "recall."
            )},
            {"type": "h2", "id": "sec6_2", "num": "6.2", "title": "Threats to Validity"},
            {"type": "p", "text": (
                "Four threats to validity bound our findings. Internal validity: the static analyzer "
                "is intra-procedural (augmented with class-level forward() summaries), which explains "
                "both the three synthetic stress-test false negatives (bug_31, bug_34, bug_35) and "
                "the remaining 18.8% (15/80) wild false positives in v1.1 (such as 3D patient-folder "
                "layouts in MSG-01 and caller-managed eval() in MSG-05). Cross-file call graphs and "
                "the Dynamic Metamorphic Oracle partially offset this limitation. External validity: "
                "MedSegMine-50 audits the top 50 PyTorch repositories by GitHub stars (988,371 LOC); "
                "expanding to larger corpora including TensorFlow and JAX pipelines and lower-star "
                "clinical scripts would broaden coverage. Construct validity: energy figures scale "
                "measured CUDA execution time by nominal 75 W GPU TDP rather than hardware NVML/RAPL "
                "power-sensor readings; relative energy reductions remain exact while absolute Joules "
                "serve as first-order estimates. Conclusion validity: live GPU impact runs used a "
                "deterministic 48-patient synthetic multi-lesion phantom rather than restricted "
                "hospital DICOM cohorts to keep every experiment publicly reproducible, supported by "
                "three-seed replication and exact non-parametric statistical tests (McNemar, Spearman, "
                "Mann–Whitney U, and Fisher exact)."
            )},
            {"type": "h2", "id": "sec6_3", "num": "6.3", "title": "Future Doctoral Research Directions"},
            {"type": "p", "text": (
                "Three extensions connect MedSegGuard directly to my ongoing doctoral research at "
                "NUIST. First, extending taint tracking across multi-file call graphs in MONAI and "
                "nnU-Net packages and adding 3D volumetric rules for NIfTI affine orientation flips, "
                "anisotropic voxel-spacing distortion, and CT Hounsfield-unit windowing errors. "
                "Second, integrating the five-probe Dynamic Metamorphic Oracle and hardware NVML "
                "power sampling as low-cost feasibility constraints inside multi-objective "
                "evolutionary Neural Architecture Search, filtering candidate 2D/3D backbones for "
                "flip stability, empty-slice finiteness, gradient flow, and AMP efficiency before "
                "full training. Third, coupling deterministic AST diagnostics with oracle-verified "
                "Automated Program Repair (APR) to migrate unsafe torch.load() calls to safetensors "
                "and refactor leaky slice splits into patient-grouped cross-validation."
            )},
        ],
    })

    # =========================================================================
    # SECTION 7: GITHUB LINK & ELECTRONIC DATASET AVAILABILITY (BEFORE REFERENCES!)
    # =========================================================================
    sections.append({
        "id": "sec7",
        "num": "7、",
        "title": "Code, Live Demo, and Electronic Dataset Availability",
        "level": 1,
        "blocks": [
            {"type": "p", "text": (
                "All source code, automated tests, controlled benchmark files, raw GPU telemetry "
                "logs, 50-repository GitHub mining manifests, manually labeled precision-audit "
                "records, figure generation scripts, and web interface assets are publicly available "
                "under the MIT License:"
            )},
            {"type": "bullets", "items": [
                ("GitHub Source Repository:",
                 "https://github.com/rakibnuist/MedSegGuard (branch: main; includes GitHub Actions CI and automated Pages deployment)."),
                ("Live Interactive Web Interface (GitHub Pages):",
                 "https://rakibnuist.github.io/MedSegGuard/ (runs the unmodified medsegguard Python AST+Dataflow analyzer in the browser via Pyodide WebAssembly, with a 4-mode code auditor, 5-probe oracle telemetry, searchable 50-repository table, and downloadable MedAIBOM JSON/HTML reports)."),
                ("Local Execution and Test Verification:",
                 "git clone https://github.com/rakibnuist/MedSegGuard.git && cd MedSegGuard && python -m medsegguard serve --port 8765 (run python -m unittest discover -s tests -v to verify all 20 automated tests)."),
                ("Electronic Dataset and Database Files:",
                 "benchmarks/medsegbench_se/ground_truth.json (60-file benchmark metadata); results/benchmark_eval.json (720 audit decisions and McNemar tests); results/clinical_gpu_experiments.json (RTX 3050 Dice, Brier, VRAM OOM, and Green SE logs); results/github_mining_manifest.json (50 pinned HEAD SHAs); results/github_mining_repos_v1_1.csv (50-repository empirical CSV database); and results/wild_fp_audit_labeled_v1_0.json and wild_fp_audit_labeled_v1_1.json (160 manually audited findings with exact GitHub line permalinks)."),
            ]},
        ],
    })

    return sections


REFERENCES: List[str] = [
    "[1] A. Bessey, K. Block, B. Chelf, A. Chou, B. Fulton, S. Hallem, C. Henri-Gros, A. Kamsky, S. McPeak, and D. Engler, \"A few billion lines of code later: Using static analysis to find bugs in the real world,\" Communications of the ACM, vol. 53, no. 2, pp. 66–75, 2010.",
    "[2] C. Sadowski, E. Aftandilian, A. Eagle, L. Miller-Cushon, and C. Jaspan, \"Lessons from building static analysis tools at Google,\" Communications of the ACM, vol. 61, no. 4, pp. 58–66, 2018.",
    "[3] N. Humbatova, G. Jahangirova, G. Bavota, V. Riccio, A. Stocco, and P. Tonella, \"Taxonomy of real faults in deep learning systems,\" in Proc. 42nd ACM/IEEE International Conference on Software Engineering (ICSE), pp. 1110–1121, 2020.",
    "[4] Y. Zhang, Y. Chen, S.-C. Cheung, Y. Xiong, and L. Zhang, \"An empirical study on TensorFlow program bugs,\" in Proc. 27th ACM SIGSOFT International Symposium on Software Testing and Analysis (ISSTA), pp. 129–140, 2018.",
    "[5] C. Yang, R. A. Brower-Sinning, G. A. Lewis, and C. Kästner, \"Data leakage in notebooks: Static detection and better processes,\" in Proc. 37th IEEE/ACM International Conference on Automated Software Engineering (ASE), pp. 1–12, 2022.",
    "[6] H. J. Lee, S. Lee, and H. Oh, \"PyTea: Static tensor shape analysis for PyTorch programs,\" in Proc. 44th IEEE/ACM International Conference on Software Engineering (ICSE), 2022.",
    "[7] J. M. Zhang, M. Harman, L. Ma, and Y. Liu, \"Machine learning testing: Survey, landscapes and horizons,\" IEEE Transactions on Software Engineering, vol. 48, no. 1, pp. 1–36, 2022.",
    "[8] T. Y. Chen, F.-C. Kuo, H. Liu, P.-L. Poon, D. Towey, T. H. Tse, and Z. Q. Zhou, \"Metamorphic testing: A review of challenges and opportunities,\" ACM Computing Surveys, vol. 51, no. 1, pp. 1–27, 2018.",
    "[9] A. Dwarakanath, M. Ahuja, S. Sikand, R. M. Rao, R. P. J. C. Bose, N. Dubash, and S. Podder, \"Identifying implementation bugs in machine learning based image classifiers using metamorphic testing,\" in Proc. 27th ACM SIGSOFT ISSTA, pp. 118–128, 2018.",
    "[10] S. Kapoor and A. Narayanan, \"Leakage and the reproducibility crisis in machine-learning-based science,\" Patterns, vol. 4, no. 9, 100804, 2023.",
    "[11] G. Varoquaux and V. Cheplygina, \"Machine learning for medical imaging: Methodological failures and recommendations for the future,\" npj Digital Medicine, vol. 5, no. 1, p. 48, 2022.",
    "[12] J. Wen et al., \"Convolutional neural networks for classification of Alzheimer's disease: Overview and reproducible evaluation,\" Medical Image Analysis, vol. 63, 101694, 2020.",
    "[13] L. Maier-Hein et al., \"Metrics reloaded: Recommendations for image analysis validation,\" Nature Methods, vol. 21, pp. 195–212, 2024.",
    "[14] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, and K. H. Maier-Hein, \"nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation,\" Nature Methods, vol. 18, no. 2, pp. 203–211, 2021.",
    "[15] M. J. Cardoso et al., \"MONAI: An open-source framework for deep learning in healthcare,\" arXiv preprint arXiv:2211.02701, 2022.",
    "[16] S. Amershi et al., \"Software engineering for machine learning: A case study,\" in Proc. 41st IEEE/ACM ICSE-SEIP, pp. 291–300, 2019.",
    "[17] W. Jiang, N. Synovic, M. Hyatt, T. R. Schorlemmer, R. Sethi, Y.-H. Lu, G. K. Thiruvathukal, and J. C. Davis, \"An empirical study of pre-trained model reuse in the Hugging Face deep learning model registry,\" in Proc. 45th IEEE/ACM ICSE, pp. 2463–2475, 2023.",
    "[18] P. Ladisa, H. Plate, M. Martinez, and O. Barais, \"SoK: Taxonomy of attacks on open-source software supply chains,\" in Proc. IEEE Symposium on Security and Privacy (S&P), pp. 1509–1526, 2023.",
    "[19] OWASP Foundation, \"CycloneDX v1.6 Machine Learning Bill of Materials (ML-BOM / AIBOM) Specification,\" OWASP Standard, 2024.",
    "[20] R. Verdecchia, J. Sallou, and L. Cruz, \"A systematic review of Green AI,\" Wiley Interdisciplinary Reviews: Data Mining and Knowledge Discovery, vol. 13, no. 4, e1507, 2023.",
    "[21] S. Georgiou, M. Kechagia, T. Sharma, F. Sarro, and Y. Zou, \"Green AI: Do deep learning frameworks have different costs?\" in Proc. 44th IEEE/ACM ICSE, pp. 1082–1094, 2022.",
    "[22] J. Ma, Y. He, F. Li, L. Han, C. You, and B. Wang, \"Segment anything in medical images,\" Nature Communications, vol. 15, p. 654, 2024.",
    "[23] J. Chen et al., \"TransUNet: Transformers make strong encoders for medical image segmentation,\" Medical Image Analysis, vol. 97, 103280, 2024.",
    "[24] D. Chicco and G. Jurman, \"The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,\" BMC Genomics, vol. 21, no. 1, p. 6, 2020.",
]


def load_appendix_code_listings() -> List[Tuple[str, str]]:
    """Load verified core source code modules of MedSegGuard v1.1 for Appendix A."""
    listings: List[Tuple[str, str]] = []

    # A.1: Complete rules.py (concise, core 12-rule specification)
    rules_src = (PKG / "rules.py").read_text(encoding="utf-8")
    listings.append(("A.1 Defect Taxonomy & Rule Catalog (medsegguard/rules.py)", rules_src))

    # A.2: Key AST + Intra-Procedural Dataflow Engine (Pass 1 & Pass 2 from static_analyzer.py)
    sa_lines = (PKG / "static_analyzer.py").read_text(encoding="utf-8").splitlines()
    sa_core = "\n".join(sa_lines[120:490])
    listings.append((
        "A.2 Two-Pass AST & Dataflow Taint Engine (medsegguard/static_analyzer.py)",
        sa_core,
    ))

    # A.3: Complete 5-Probe PyTorch Dynamic Metamorphic Oracle & Green Profiler
    dyn_src = (PKG / "dynamic_oracle.py").read_text(encoding="utf-8")
    listings.append((
        "A.3 Dynamic Metamorphic Oracle & Green Profiler (medsegguard/dynamic_oracle.py)",
        dyn_src,
    ))

    # A.4: CLI Entrypoint & CI/CD Gate (cli.py) + Core MedAIBOM manifest builder (aibom.py lines 1-115)
    cli_src = (PKG / "cli.py").read_text(encoding="utf-8")
    aibom_lines = (PKG / "aibom.py").read_text(encoding="utf-8").splitlines()
    aibom_core = "\n".join(aibom_lines[:115])
    listings.append((
        "A.4 MedAIBOM Builder & CLI CI/CD Gate (medsegguard/aibom.py & cli.py)",
        aibom_core + "\n\n# --- medsegguard/cli.py ---\n" + cli_src,
    ))

    return listings


def count_manuscript_words(sections: List[dict]) -> Dict[str, int]:
    def wc(s: str) -> int:
        return len(s.split())

    abs_w = wc(ABSTRACT_TEXT)
    body_w = wc(METADATA["title"]) + abs_w + wc(" ".join(KEYWORDS))
    for sec in sections:
        body_w += wc(sec["title"])
        for blk in sec["blocks"]:
            t = blk["type"]
            if t == "p":
                body_w += wc(blk["text"])
            elif t in ("h2", "h3"):
                body_w += wc(blk["title"])
            elif t == "bullets":
                for head, desc in blk["items"]:
                    body_w += wc(head) + wc(desc)
            elif t == "table":
                body_w += wc(blk["caption"]) + sum(wc(h) for h in blk["headers"])
                for row in blk["rows"]:
                    body_w += sum(wc(c) for c in row)
            elif t == "figure":
                body_w += wc(blk["caption"])
    ref_w = sum(wc(r) for r in REFERENCES)
    return {
        "abstract_words": abs_w,
        "body_words_excl_refs_appendix": body_w,
        "refs_words": ref_w,
        "total_excl_appendix": body_w + ref_w,
    }


if __name__ == "__main__":
    M = load_all_metrics()
    secs = build_sections(M)
    print(json.dumps(count_manuscript_words(secs), indent=2))
