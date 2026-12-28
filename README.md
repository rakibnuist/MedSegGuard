# MedSegGuard

[![CI Tests & Live Studio](https://github.com/rakibnuist/MedSegGuard/actions/workflows/ci-and-pages.yml/badge.svg)](https://github.com/rakibnuist/MedSegGuard/actions/workflows/ci-and-pages.yml)
[![Live Studio](https://img.shields.io/badge/Live%20Web%20Studio-GitHub%20Pages-0D9488?style=flat)](https://rakibnuist.github.io/MedSegGuard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-0F172A.svg)](https://www.python.org/)

**Static–Dynamic Program Analysis, Clinical Data-Leakage Auditing, and Supply-Chain Verification for PyTorch Medical Image Segmentation Pipelines**

- **Live Interactive Web Studio (Zero-Install):** [https://rakibnuist.github.io/MedSegGuard/](https://rakibnuist.github.io/MedSegGuard/) *(runs the exact unmodified `medsegguard` Python AST + Dataflow engine live in your browser via Pyodide WebAssembly)*
- **Official NUIST Course Report (PDF & Editable DOCX):** [`NUIST_Computer_Software_Progress_Course_Report_202651200012_Abdullah_Al_Rakib.pdf`](report/NUIST_Computer_Software_Progress_Course_Report_202651200012_Abdullah_Al_Rakib.pdf) | [`.docx`](report/NUIST_Computer_Software_Progress_Course_Report_202651200012_Abdullah_Al_Rakib.docx)
- **Compact IEEE-Style Summary Paper (PDF):** [`report/MedSegGuard_Final_Course_Report.pdf`](report/MedSegGuard_Final_Course_Report.pdf)
- **Author:** Abdullah Al Rakib (杜广志), PhD Researcher (ID: `202651200012`)
- **Affiliation:** School of Computer Science & School of Software, Nanjing University of Information Science & Technology (NUIST), Nanjing, China
- **Contact:** `202651200012@nuist.edu.cn`

---

## Why MedSegGuard?

Medical image segmentation pipelines routinely fail **silently** without raising Python syntax or runtime exceptions:
1. **Clinical Data Leakage (`MSG-01`–`MSG-03`):** Randomly splitting 2D slices across train/validation leaks slices from the same patient (`+11.6%` fake validation illusion), or normalizing before splitting.
2. **Segmentation Semantics & Numerics (`MSG-04`–`MSG-08`):** Applying `sigmoid()` inside `forward()` before `BCEWithLogitsLoss` collapses unseen Dice by **−91.6%** with zero runtime errors; omitting `eps` in Dice causes `NaN` on **10.65%** of lesion-free slices; bilinearly resizing masks corrupts discrete labels.
3. **AI Supply-Chain Security (`MSG-09`–`MSG-10`):** Legacy `torch.load()` without `weights_only=True` or `pickle.load()` exposes clinical workstations to CWE-502 RCE; unpinned Hub/HF downloads risk silent model drift.
4. **Green SE & GPU Robustness (`MSG-11`–`MSG-12`):** Accumulating attached loss tensors leaks autograd graphs (**452.7×** VRAM inflation → real CUDA OOM crash), while FP32-only CUDA training wastes **45.0%** avoidable GPU energy.

---

## Run Live Right Now

### Option 1 — Online Web Studio (No Install Needed)
Open **[https://rakibnuist.github.io/MedSegGuard/](https://rakibnuist.github.io/MedSegGuard/)**:
- Audit curated `MedSegBench-SE` clinical pipelines or upload/paste any PyTorch `.py` file.
- Switch live between **Full AST+Dataflow**, **AST-Syntax**, **Security-Only**, and **Regex** baselines.
- Inspect **Clinical Trust Score (0–100)**, **CycloneDX-Lite MedAIBOM JSON**, and export standalone **HTML Audit Dashboards**.

### Option 2 — Local Live Studio + Real PyTorch GPU/CPU Dynamic Oracle
Zero external dependencies are required for the static engine and web studio (`torch` automatically enables live 5-probe PyTorch Metamorphic Oracle & CUDA/CPU Green Profiling):

```bash
git clone https://github.com/rakibnuist/MedSegGuard.git
cd MedSegGuard

# Launch the interactive web studio on http://127.0.0.1:8765
python -m medsegguard serve --port 8765
```

### Option 3 — CLI & CI/CD Pipeline Gate

```bash
# Optional editable install (`medsegguard` CLI command)
pip install -e .

# Audit a PyTorch medical segmentation pipeline with CI gate (exit code 2 on CRITICAL)
python -m medsegguard benchmarks/medsegbench_se/bug_12_breast_us.py \
  --aibom results/demo_bug12_aibom.json \
  --html results/demo_bug12_dashboard.html --fail-on-critical
```

---

## Reproducing All Paper Experiments & Tests

```bash
# 1. Run full automated unit, static, dynamic oracle, and HTTP server test suite
python -m unittest discover -s tests -v

# 2. Reproduce Experiment 1 (MedSegBench-SE: 60 files, 4 baselines, exact McNemar tests)
python experiments/build_and_eval_medsegbench.py

# 3. Reproduce Experiments 2 & 3 (Live CUDA GPU Clinical Impact, Green Profiling & Wild Audit)
python experiments/run_clinical_impact_gpu.py

# 4. Regenerate all 4 publication-grade 300-DPI figures
python experiments/generate_paper_figures.py
```

---

## Headline Empirical Results (NVIDIA RTX 3050 + PyTorch 2.14)

| Evaluation Dimension | Key Verified Measurement |
| :--- | :--- |
| **MedSegBench-SE (60 files, 132 defects)** | **`1.000` Precision, `0.977` Recall, `0.989` F1, `0.986` MCC**, **`0/24` clean-control FPs** at `1.70 ms/file` ($p = 2.91 \times 10^{-11}$ vs. AST-Syntax `0.811` MCC; $p = 2.20 \times 10^{-32}$ vs. Regex `0.547` MCC) |
| **Live Clinical Impact (`MedUNet2D`, 3 seeds)** | `MSG-01` slice leakage: **`+11.6%` fake Val–Test gap** (`0.657` vs. `0.541`); `MSG-04` double-sigmoid: **`−91.6%` Dice collapse** (`0.672 → 0.057`, 0 exceptions); `MSG-06`: **`10.65%` NaN** on empty slices |
| **Live Autograd Leak (`MSG-05/11`)** | Peak VRAM climbs **`452.7×`** (`7.88 MB → 3,567 MB`) → real `torch.OutOfMemoryError` at Batch 24 |
| **Green SE (`MSG-12`, 256×256)** | AMP-FP16 delivers **`1.82×` speedup**, **`−47.1%` peak VRAM**, and **`−45.0%` estimated energy** |
| **Wild Repository Audit (External Validity)** | Audited **45 real medical segmentation NAS scripts (`19,376` LOC)** in **`1.15 s` (`16,914 LOC/s`)**, zero crashes, surfacing **9 real defects** (`8` CWE-502 `torch.load` + `1` missing seed) |
| **MedSegMine-50 GitHub Mining Study (`v1.1`)** | Audited **50 flagship PyTorch medical segmentation repos (`66,264` ★, `5,023` `.py` files, `988,371` LOC)** in **`34.18 s` (`28,919 LOC/s`, 0 crashes)** — **92.0% (`46/50`)** ship CWE-502 `torch.load`; empirical hardening (`v1.0 → v1.1`) cut alerts **`−31.0%` (`846 → 584`)** and boosted manually audited wild precision from **`55.0% → 81.2%`** (`+26.2 pp`, Fisher $p = 0.00062$) with **zero benchmark regression**. Full study: [`mining_study/MEDSEGMINE_50_REPORT.md`](mining_study/MEDSEGMINE_50_REPORT.md) |

---

## Repository Structure

```text
MedSegGuard/
├── medsegguard/                 # Zero-dependency Python analyzer package & HTTP studio server
│   ├── rules.py                 # 12 clinical-AI defect rules (MSG-01..MSG-12) across 4 pillars
│   ├── static_analyzer.py       # Two-pass AST + intra-procedural dataflow taint engine (+ 3 baselines)
│   ├── dynamic_oracle.py        # 5-probe PyTorch Metamorphic Oracle + CUDA/CPU Green Profiler
│   ├── aibom.py                 # CycloneDX-Lite MedAIBOM JSON & standalone HTML report generator
│   ├── server.py                # Zero-dependency local HTTP studio & REST API (`medsegguard serve`)
│   └── cli.py                   # CLI entrypoint & CI/CD exit-code gating
├── docs/                        # Dual-mode MedSegGuard Live Studio (Local + GitHub Pages Pyodide)
├── benchmarks/medsegbench_se/   # 60 multi-modality medical segmentation scripts + ground_truth.json
├── experiments/                 # Reproducible benchmark, live GPU, and figure scripts
├── results/                     # Verified JSON telemetry + sample MedAIBOM JSON & HTML dashboards
├── figures/                     # 4 publication-grade 300-DPI figures (Figs. 1–4)
├── report/                      # 10-page IEEE two-column Final Course Report PDF
├── scripts/                     # Asset sync script for GitHub Pages static bundle
├── tests/                       # Automated unit, oracle, CLI, and HTTP server tests
└── .github/workflows/           # CI test gate + automatic GitHub Pages deployment
```
