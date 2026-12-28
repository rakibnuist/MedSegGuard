"""CycloneDX-inspired Medical-AI Bill of Materials (MedAIBOM) Generator &
Self-Contained HTML Audit Report Exporter (Week 12 Trustworthy SE).
"""

from __future__ import annotations

import ast
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .rules import Finding, RULES

TOOL_VERSION = "1.1.0"


def _extract_imports_and_models_from_source(source: str, filename: str) -> Tuple[List[str], List[str]]:
    imports = set()
    model_classes = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.ClassDef):
            for base in node.bases:
                bstr = ast.unparse(base) if hasattr(ast, "unparse") else ""
                if "Module" in bstr:
                    model_classes.add(f"{filename}::{node.name}")
    return sorted(imports), sorted(model_classes)


def _extract_imports_and_models(py_files: List[Path]) -> Tuple[List[str], List[str]]:
    imports = set()
    model_classes = set()
    for p in py_files:
        src = p.read_text(encoding="utf-8", errors="ignore")
        imp, cls = _extract_imports_and_models_from_source(src, p.name)
        imports.update(imp)
        model_classes.update(cls)
    return sorted(imports), sorted(model_classes)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _build_aibom_dict(
    target_label: str,
    files_scanned: int,
    imports: List[str],
    model_classes: List[str],
    digests: Dict[str, str],
    findings: List[Finding],
    oracle_results: Optional[List[dict]] = None,
    green_profile: Optional[dict] = None,
) -> dict:
    sev_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    pillar_counts: Dict[str, int] = {}
    for f in findings:
        sev_counts[f.severity] = sev_counts.get(f.severity, 0) + 1
        pillar_counts[f.pillar] = pillar_counts.get(f.pillar, 0) + 1

    # Clinical Trust Readiness Score (0..100)
    penalty = (
        sev_counts["CRITICAL"] * 25
        + sev_counts["HIGH"] * 12
        + sev_counts["MEDIUM"] * 6
        + sev_counts["LOW"] * 2
    )
    trust_score = max(0, 100 - penalty)
    gate_status = "PASS" if (sev_counts["CRITICAL"] == 0 and sev_counts["HIGH"] == 0) else "FAIL"

    return {
        "bomFormat": "MedAIBOM-CycloneDX-Lite",
        "specVersion": "1.0",
        "tool": {"name": "MedSegGuard", "version": TOOL_VERSION},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target": target_label,
        "summary": {
            "files_scanned": files_scanned,
            "total_findings": len(findings),
            "severity_breakdown": sev_counts,
            "pillar_breakdown": pillar_counts,
            "clinical_trust_score": trust_score,
            "ci_gate_status": gate_status,
        },
        "components": {
            "python_dependencies": imports,
            "segmentation_model_classes": model_classes,
            "source_file_digests_sha256": digests,
        },
        "static_findings": [f.to_dict() for f in findings],
        "dynamic_oracle_checks": oracle_results or [],
        "green_efficiency_profile": green_profile or {},
    }


def generate_med_aibom_from_source(
    source: str,
    filename: str,
    findings: List[Finding],
    oracle_results: Optional[List[dict]] = None,
    green_profile: Optional[dict] = None,
) -> dict:
    """Build a MedAIBOM JSON manifest directly from in-memory Python source (used by Web UI & Pyodide)."""
    imports, model_classes = _extract_imports_and_models_from_source(source, filename)
    digest = hashlib.sha256(source.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return _build_aibom_dict(
        target_label=filename,
        files_scanned=1,
        imports=imports,
        model_classes=model_classes,
        digests={filename: digest},
        findings=findings,
        oracle_results=oracle_results,
        green_profile=green_profile,
    )


def generate_med_aibom(
    target_path: Path | str,
    findings: List[Finding],
    oracle_results: Optional[List[dict]] = None,
    green_profile: Optional[dict] = None,
) -> dict:
    """Build a structured MedAIBOM JSON manifest capturing provenance, dependencies, and risks."""
    target = Path(target_path)
    py_files = [target] if target.is_file() else sorted(
        p for p in target.rglob("*.py") if "__pycache__" not in p.parts
    )
    imports, model_classes = _extract_imports_and_models(py_files)
    digests = {p.name: _sha256_file(p)[:16] for p in py_files[:50]}
    return _build_aibom_dict(
        target_label=str(target),
        files_scanned=len(py_files),
        imports=imports,
        model_classes=model_classes,
        digests=digests,
        findings=findings,
        oracle_results=oracle_results,
        green_profile=green_profile,
    )


def render_html_string(aibom: dict) -> str:
    """Render a self-contained HTML audit dashboard string from a MedAIBOM dictionary."""
    s = aibom["summary"]
    sev = s["severity_breakdown"]
    status_col = "#059669" if s["ci_gate_status"] == "PASS" else "#C81E3A"

    rows = []
    for f in aibom["static_findings"]:
        scol = {"CRITICAL": "#C81E3A", "HIGH": "#D97706", "MEDIUM": "#2563EB", "LOW": "#0D9488"}.get(f["severity"], "#334155")
        rows.append(
            f"<tr>"
            f"<td><b>{html.escape(f['rule_id'])}</b></td>"
            f"<td><span style='background:{scol};color:#fff;padding:2px 7px;border-radius:4px;font-size:11px;font-weight:700'>{html.escape(f['severity'])}</span></td>"
            f"<td>{html.escape(Path(f['file_path']).name)}:{f['line']}</td>"
            f"<td><b>{html.escape(f['message'])}</b><br><code style='font-size:11px;color:#475569'>{html.escape(f['evidence'])}</code></td>"
            f"<td style='font-size:12px;color:#0F766E'>{html.escape(f['remediation'])}</td>"
            f"</tr>"
        )
    if not rows:
        rows.append("<tr><td colspan='5' style='text-align:center;color:#059669;font-weight:700'>Zero defects detected — Clinical CI/CD Gate PASSED!</td></tr>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MedSegGuard Clinical-AI Audit Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#F7F9FC; color:#0F172A; margin:0; padding:28px; }}
  .wrap {{ max-width:1120px; margin:0 auto; }}
  .hero {{ background:#0B1221; color:#F8FAFC; padding:22px 26px; border-radius:10px; border-top:5px solid {status_col}; }}
  .hero h1 {{ margin:0 0 6px 0; font-size:22px; }}
  .kpis {{ display:flex; gap:14px; margin:18px 0; }}
  .kpi {{ flex:1; background:#fff; border:1px solid #DCE3EE; border-radius:8px; padding:14px; text-align:center; }}
  .kpi .v {{ font-size:26px; font-weight:800; }}
  .kpi .l {{ font-size:12px; color:#64748B; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border-radius:8px; overflow:hidden; box-shadow:0 1px 3px rgba(0,0,0,0.06); }}
  th {{ background:#0F172A; color:#fff; padding:10px 12px; text-align:left; font-size:12px; }}
  td {{ border-bottom:1px solid #E2E8F0; padding:10px 12px; font-size:13px; vertical-align:top; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div style="font-family:monospace;font-size:11px;color:#2DD4BF">MEDSEGGUARD v1.0 · CLINICAL-AI STATIC–DYNAMIC &amp; SUPPLY-CHAIN AUDITOR</div>
    <h1>MedAIBOM Security &amp; Reliability Audit Report</h1>
    <div style="font-size:13px;color:#CBD5E1">Target: <code>{html.escape(aibom['target'])}</code> &nbsp;·&nbsp; CI Gate: <b style="color:{status_col}">{s['ci_gate_status']}</b></div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="v" style="color:{status_col}">{s['clinical_trust_score']}/100</div><div class="l">Clinical Trust Score</div></div>
    <div class="kpi"><div class="v" style="color:#C81E3A">{sev['CRITICAL']}</div><div class="l">Critical Findings</div></div>
    <div class="kpi"><div class="v" style="color:#D97706">{sev['HIGH']}</div><div class="l">High Findings</div></div>
    <div class="kpi"><div class="v" style="color:#2563EB">{sev['MEDIUM'] + sev['LOW']}</div><div class="l">Medium / Low</div></div>
    <div class="kpi"><div class="v">{s['files_scanned']}</div><div class="l">Files Audited</div></div>
  </div>
  <table>
    <thead><tr><th>Rule</th><th>Severity</th><th>Location</th><th>Finding &amp; Evidence</th><th>Remediation</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</div>
</body>
</html>"""


def render_html_report(aibom: dict, out_path: Path | str) -> Path:
    """Export a clean self-contained HTML audit dashboard from a MedAIBOM dictionary."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html_string(aibom), encoding="utf-8")
    return out
