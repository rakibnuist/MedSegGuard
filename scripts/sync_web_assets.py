#!/usr/bin/env python3
"""Synchronize Python engine files, presets, experiment JSONs, figures, and PDF
into docs/ so MedSegGuard Live Studio works both locally (`medsegguard serve`)
and statically on GitHub Pages via Pyodide WebAssembly CPython.
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medsegguard.rules import RULES
from medsegguard.server import CURATED_PRESETS, BENCH_DIR, RESULTS_DIR, FIGURES_DIR, REPORT_PDF

DOCS = ROOT / "docs"
PY_DST = DOCS / "py" / "medsegguard"
DATA_DST = DOCS / "data"
FIG_DST = DOCS / "assets" / "figures"


def main() -> None:
    PY_DST.mkdir(parents=True, exist_ok=True)
    DATA_DST.mkdir(parents=True, exist_ok=True)
    FIG_DST.mkdir(parents=True, exist_ok=True)

    # 1. Sync pure-stdlib Python engine modules for in-browser Pyodide execution
    for fname in ("rules.py", "static_analyzer.py", "aibom.py"):
        shutil.copy2(ROOT / "medsegguard" / fname, PY_DST / fname)
    (PY_DST / "__init__.py").write_text(
        '"""Browser-ready pure-Python subset of MedSegGuard."""\n'
        "from .rules import RULES, RuleSpec, Finding\n"
        "from .static_analyzer import analyze_source\n"
        "from .aibom import generate_med_aibom_from_source, render_html_string\n",
        encoding="utf-8",
    )

    # 2. Export curated MedSegBench-SE presets JSON
    presets = []
    for p in CURATED_PRESETS:
        fpath = BENCH_DIR / p["file"]
        if fpath.exists():
            presets.append({**p, "code": fpath.read_text(encoding="utf-8", errors="ignore")})
    (DATA_DST / "presets.json").write_text(json.dumps(presets, indent=2), encoding="utf-8")

    # 3. Export 12-rule catalog JSON
    (DATA_DST / "rules.json").write_text(
        json.dumps([asdict(r) for r in RULES.values()], indent=2), encoding="utf-8"
    )

    # 4. Export combined empirical results JSON (sanitize local home directory path for public Pages)
    bench = json.loads((RESULTS_DIR / "benchmark_eval.json").read_text()) if (RESULTS_DIR / "benchmark_eval.json").exists() else {}
    gpu = json.loads((RESULTS_DIR / "clinical_gpu_experiments.json").read_text()) if (RESULTS_DIR / "clinical_gpu_experiments.json").exists() else {}
    if isinstance(gpu.get("wild_codebase_audit"), dict) and "target" in gpu["wild_codebase_audit"]:
        gpu["wild_codebase_audit"]["target"] = "medical-seg-nas-repo/scripts (45 Python files)"
    mining_v11 = json.loads((RESULTS_DIR / "github_mining_study_v1_1.json").read_text()) if (RESULTS_DIR / "github_mining_study_v1_1.json").exists() else {}
    mining_v10 = json.loads((RESULTS_DIR / "github_mining_study_v1_0.json").read_text()) if (RESULTS_DIR / "github_mining_study_v1_0.json").exists() else {}
    audit_v10 = json.loads((RESULTS_DIR / "wild_fp_audit_labeled_v1_0.json").read_text()) if (RESULTS_DIR / "wild_fp_audit_labeled_v1_0.json").exists() else {}
    audit_v11 = json.loads((RESULTS_DIR / "wild_fp_audit_labeled_v1_1.json").read_text()) if (RESULTS_DIR / "wild_fp_audit_labeled_v1_1.json").exists() else {}
    mining_bundle = {
        "v1_1": mining_v11,
        "v1_0_summary": mining_v10.get("corpus_summary", {}),
        "audit_v1_0": {k: v for k, v in audit_v10.items() if k != "labeled_samples"},
        "audit_v1_1": {k: v for k, v in audit_v11.items() if k != "labeled_samples"},
        "highlighted_tp_samples": [s for s in audit_v11.get("labeled_samples", []) if s.get("manual_label") == "TP"][:24],
    }
    (DATA_DST / "experiments.json").write_text(
        json.dumps({"benchmark": bench, "clinical_gpu": gpu, "mining": mining_bundle}, indent=2), encoding="utf-8"
    )

    # 5. Copy 300-DPI figures and 10-page IEEE report PDF
    for fig in sorted(FIGURES_DIR.glob("fig*.png")):
        shutil.copy2(fig, FIG_DST / fig.name)
    if REPORT_PDF.exists():
        shutil.copy2(REPORT_PDF, DOCS / "assets" / REPORT_PDF.name)

    # 6. Prevent GitHub Pages Jekyll from skipping underscore files (__init__.py)
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    print(f"Synced MedSegGuard Live Studio assets -> {DOCS}")
    print(f"  Presets: {len(presets)} | Rules: {len(RULES)} | Figures: {len(list(FIG_DST.glob('*.png')))}")


if __name__ == "__main__":
    main()
