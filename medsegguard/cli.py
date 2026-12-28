"""Command-line interface for MedSegGuard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from . import __version__
from .static_analyzer import analyze_file, analyze_directory
from .aibom import generate_med_aibom, render_html_report


def main(argv: List[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "serve":
        sp = argparse.ArgumentParser(
            prog="medsegguard serve",
            description="Launch the interactive MedSegGuard Live Studio web application.",
        )
        sp.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
        sp.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
        sargs = sp.parse_args(raw_argv[1:])
        from .server import run_server

        return run_server(host=sargs.host, port=sargs.port)

    parser = argparse.ArgumentParser(
        prog="medsegguard",
        description="MedSegGuard: Static–Dynamic & Supply-Chain Auditor for PyTorch Medical Image Segmentation. "
        "Run 'medsegguard serve' to launch the interactive web studio.",
    )
    parser.add_argument("target", help="Python file or directory to audit (or 'serve' to start Web Studio)")
    parser.add_argument(
        "--mode",
        choices=["full", "ast_syntax", "security_only", "regex"],
        default="full",
        help="Analysis engine mode (default: full)",
    )
    parser.add_argument("--aibom", type=str, default=None, help="Output path for MedAIBOM JSON manifest")
    parser.add_argument("--html", type=str, default=None, help="Output path for HTML audit dashboard")
    parser.add_argument("--fail-on-critical", action="store_true", help="Return exit code 2 if CRITICAL findings exist")
    args = parser.parse_args(raw_argv)

    target = Path(args.target)
    if not target.exists():
        print(f"ERROR: Target does not exist: {target}", file=sys.stderr)
        return 1

    if target.is_file():
        findings = analyze_file(target, mode=args.mode)
    else:
        by_file = analyze_directory(target, mode=args.mode)
        findings = [f for flist in by_file.values() for f in flist]

    aibom = generate_med_aibom(target, findings)
    s = aibom["summary"]

    print(f"=== MedSegGuard v{__version__} Audit ({args.mode}) ===")
    print(f"Target       : {target}")
    print(f"Files Scanned: {s['files_scanned']} | Total Findings: {s['total_findings']}")
    print(f"Severity     : {s['severity_breakdown']}")
    print(f"Trust Score  : {s['clinical_trust_score']}/100 | CI Gate: {s['ci_gate_status']}")
    for f in findings[:25]:
        print(f"  [{f.severity:8s}] {f.rule_id}  {Path(f.file_path).name}:{f.line} — {f.message}")
    if len(findings) > 25:
        print(f"  ... ({len(findings) - 25} more findings)")

    if args.aibom:
        out_j = Path(args.aibom)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(aibom, indent=2), encoding="utf-8")
        print(f"MedAIBOM JSON written -> {out_j}")

    if args.html:
        out_h = render_html_report(aibom, args.html)
        print(f"HTML Dashboard written -> {out_h}")

    if args.fail_on_critical and s["severity_breakdown"]["CRITICAL"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
