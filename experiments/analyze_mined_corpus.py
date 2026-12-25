#!/usr/bin/env python3
"""Reproducible GitHub Mining Study — Stage 2: Full-Scale MedSegGuard Audit,
Statistical Analysis (Spearman, Mann-Whitney U, Fisher Exact), and Stratified
Manual Precision Audit Sampling.

Usage:
    python experiments/analyze_mined_corpus.py --tag v1_0
    python experiments/analyze_mined_corpus.py --tag v1_1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medsegguard.rules import RULES
from medsegguard.static_analyzer import analyze_source

RESULTS_DIR = ROOT / "results"
CACHE_DIR = Path(os.environ.get("MEDSEGGUARD_MINING_CACHE", str(Path.home() / ".cache" / "medsegguard_mining")))

SKIP_DIR_PARTS = {
    ".git", "__pycache__", ".venv", "venv", "build", "dist",
    "tests", "test", "testing", "unittest", "docs", "doc",
    "site-packages", "node_modules", ".eggs",
}
SKIP_FILENAMES = {"setup.py", "conftest.py"}


def collect_production_py_files(repo_dir: Path) -> Tuple[List[Path], int]:
    prod: List[Path] = []
    skipped_tests = 0
    for p in sorted(repo_dir.rglob("*.py")):
        rel_parts = {part.lower() for part in p.relative_to(repo_dir).parts[:-1]}
        if rel_parts & SKIP_DIR_PARTS or p.name.lower() in SKIP_FILENAMES or p.name.lower().startswith("test_"):
            skipped_tests += 1
            continue
        prod.append(p)
    return prod, skipped_tests


def extract_context(lines: List[str], lineno: int, radius: int = 5) -> str:
    lo = max(1, lineno - radius)
    hi = min(len(lines), lineno + radius)
    out = []
    for ln in range(lo, hi + 1):
        marker = ">>" if ln == lineno else "  "
        out.append(f"{marker} {ln:4d} | {lines[ln - 1][:160]}")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1_0", help="Study snapshot tag (e.g., v1_0 or v1_1)")
    parser.add_argument("--sample-per-rule", type=int, default=8, help="Stratified audit samples per rule")
    args = parser.parse_args()

    manifest_path = RESULTS_DIR / "github_mining_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing manifest: {manifest_path}. Run experiments/mine_github_medseg.py first.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    repos_meta = manifest["repositories"]

    per_repo_records: List[dict] = []
    all_findings_pool: Dict[str, List[dict]] = defaultdict(list)

    total_files = 0
    total_skipped_tests = 0
    total_loc = 0
    total_scan_ms = 0.0
    total_crashes = 0
    total_syntax_errors = 0

    rule_instance_counts = Counter()
    rule_repo_counts = Counter()
    pillar_instance_counts = Counter()
    pillar_repo_counts = Counter()
    sev_instance_counts = Counter()

    print(f"=== MedSegGuard GitHub Mining Audit ({args.tag}) on {len(repos_meta)} Repositories ===")

    for idx, meta in enumerate(repos_meta, 1):
        repo_dir = CACHE_DIR / meta["local_dir_name"]
        if not repo_dir.exists():
            print(f"  [WARN] Missing local cache for {meta['full_name']}")
            continue

        py_files, skipped_t = collect_production_py_files(repo_dir)
        repo_loc = 0
        repo_findings = []
        repo_syntax_errs = 0
        repo_crashes = 0

        t0 = time.perf_counter()
        for pf in py_files:
            try:
                src = pf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            lines = src.splitlines()
            repo_loc += len(lines)
            rel_path = pf.relative_to(repo_dir).as_posix()

            try:
                findings = analyze_source(src, rel_path, mode="full")
            except SyntaxError:
                repo_syntax_errs += 1
                findings = []
            except Exception:
                repo_crashes += 1
                findings = []

            for f in findings:
                repo_findings.append(f)
                all_findings_pool[f.rule_id].append({
                    "rule_id": f.rule_id,
                    "severity": f.severity,
                    "pillar": f.pillar,
                    "repo": meta["full_name"],
                    "stars": meta["stars"],
                    "commit_sha": meta["commit_sha"],
                    "rel_path": rel_path,
                    "line": f.line,
                    "github_permalink": f"https://github.com/{meta['full_name']}/blob/{meta['commit_sha']}/{rel_path}#L{f.line}",
                    "message": f.message,
                    "evidence": f.evidence,
                    "code_context": extract_context(lines, f.line, radius=5),
                })

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_files += len(py_files)
        total_skipped_tests += skipped_t
        total_loc += repo_loc
        total_scan_ms += elapsed_ms
        total_crashes += repo_crashes
        total_syntax_errors += repo_syntax_errs

        by_rule = Counter(f.rule_id for f in repo_findings)
        by_pillar = Counter(f.pillar for f in repo_findings)
        by_sev = Counter(f.severity for f in repo_findings)

        for r, cnt in by_rule.items():
            rule_instance_counts[r] += cnt
            rule_repo_counts[r] += 1
        for p, cnt in by_pillar.items():
            pillar_instance_counts[p] += cnt
            pillar_repo_counts[p] += 1
        for s, cnt in by_sev.items():
            sev_instance_counts[s] += cnt

        penalty = by_sev["CRITICAL"] * 25 + by_sev["HIGH"] * 12 + by_sev["MEDIUM"] * 6 + by_sev["LOW"] * 2
        trust_score = max(0, 100 - penalty)
        ci_gate = "PASS" if (by_sev["CRITICAL"] == 0 and by_sev["HIGH"] == 0) else "FAIL"
        kloc = max(0.001, repo_loc / 1000.0)

        rec = {
            "full_name": meta["full_name"],
            "html_url": meta["html_url"],
            "stars": meta["stars"],
            "forks": meta["forks"],
            "license": meta["license"],
            "created_year": int(meta["created_at"][:4]),
            "pushed_year": int(meta["pushed_at"][:4]),
            "commit_sha": meta["commit_sha"],
            "py_files": len(py_files),
            "skipped_test_files": skipped_t,
            "total_loc": repo_loc,
            "scan_ms": round(elapsed_ms, 2),
            "loc_per_sec": round(repo_loc / max(1e-6, elapsed_ms / 1000.0), 1),
            "total_findings": len(repo_findings),
            "findings_per_kloc": round(len(repo_findings) / kloc, 3),
            "critical": by_sev["CRITICAL"],
            "high": by_sev["HIGH"],
            "medium": by_sev["MEDIUM"],
            "low": by_sev["LOW"],
            "clinical_trust_score": trust_score,
            "ci_gate_status": ci_gate,
            "by_rule": {rid: by_rule.get(rid, 0) for rid in sorted(RULES.keys())},
            "by_pillar": dict(by_pillar),
        }
        per_repo_records.append(rec)
        print(
            f"  [{idx:02d}/{len(repos_meta)}] {meta['full_name']:38s} ★{meta['stars']:5d} | "
            f"{len(py_files):4d} files {repo_loc:7d} LOC | {len(repo_findings):4d} findings "
            f"(C:{by_sev['CRITICAL']:2d} H:{by_sev['HIGH']:2d} M:{by_sev['MEDIUM']:2d} L:{by_sev['LOW']:2d}) | {elapsed_ms:6.1f} ms"
        )

    n_repos = len(per_repo_records)
    repos_with_any = sum(1 for r in per_repo_records if r["total_findings"] > 0)
    repos_failing_ci = sum(1 for r in per_repo_records if r["ci_gate_status"] == "FAIL")
    repos_with_critical = sum(1 for r in per_repo_records if r["critical"] > 0)

    # --- Statistical Analyses (RQ-M2 & RQ-M3) ---
    stars_arr = np.array([r["stars"] for r in per_repo_records], dtype=float)
    loc_arr = np.array([r["total_loc"] for r in per_repo_records], dtype=float)
    f_arr = np.array([r["total_findings"] for r in per_repo_records], dtype=float)
    dens_arr = np.array([r["findings_per_kloc"] for r in per_repo_records], dtype=float)
    crit_arr = np.array([r["critical"] for r in per_repo_records], dtype=float)

    rho_stars_dens, p_stars_dens = spearmanr(stars_arr, dens_arr)
    rho_stars_total, p_stars_total = spearmanr(stars_arr, f_arr)
    rho_loc_total, p_loc_total = spearmanr(loc_arr, f_arr)
    rho_stars_crit, p_stars_crit = spearmanr(stars_arr, crit_arr)

    # Top-quartile stars vs remaining repos (Mann-Whitney U)
    q75 = float(np.percentile(stars_arr, 75))
    flagship = [r for r in per_repo_records if r["stars"] >= q75]
    others = [r for r in per_repo_records if r["stars"] < q75]
    mw_dens_stat, mw_dens_p = mannwhitneyu(
        [r["findings_per_kloc"] for r in flagship],
        [r["findings_per_kloc"] for r in others],
        alternative="two-sided",
    )

    # Temporal split: Legacy (created <= 2022) vs Modern Foundation Era (created >= 2023)
    legacy = [r for r in per_repo_records if r["created_year"] <= 2022]
    modern = [r for r in per_repo_records if r["created_year"] >= 2023]

    temporal_tests = {}
    for rid in ("MSG-01", "MSG-02", "MSG-04", "MSG-09", "MSG-10", "MSG-11", "MSG-12"):
        leg_hit = sum(1 for r in legacy if r["by_rule"].get(rid, 0) > 0)
        mod_hit = sum(1 for r in modern if r["by_rule"].get(rid, 0) > 0)
        if legacy and modern:
            _, p_fish = fisher_exact([[leg_hit, len(legacy) - leg_hit], [mod_hit, len(modern) - mod_hit]])
        else:
            p_fish = 1.0
        temporal_tests[rid] = {
            "legacy_repos_hit": leg_hit,
            "legacy_total": len(legacy),
            "legacy_pct": round(100.0 * leg_hit / max(1, len(legacy)), 1),
            "modern_repos_hit": mod_hit,
            "modern_total": len(modern),
            "modern_pct": round(100.0 * mod_hit / max(1, len(modern)), 1),
            "fisher_exact_p": float(p_fish),
        }

    # --- Stratified Manual Precision Audit Sample (RQ-M4) ---
    rng = random.Random(2026)
    audit_sample: List[dict] = []
    sid = 1
    for rid in sorted(RULES.keys()):
        pool = list(all_findings_pool.get(rid, []))
        if not pool:
            continue
        # Diversify across repositories first (up to 2 findings per repo) so no single giant repo dominates
        by_r: Dict[str, List[dict]] = defaultdict(list)
        for item in pool:
            by_r[item["repo"]].append(item)
        repo_names = sorted(by_r.keys())
        rng.shuffle(repo_names)
        chosen: List[dict] = []
        round_idx = 0
        while len(chosen) < min(args.sample_per_rule, len(pool)) and round_idx < 4:
            for rn in repo_names:
                if len(chosen) >= args.sample_per_rule:
                    break
                if round_idx == 0:
                    rng.shuffle(by_r[rn])
                if round_idx < len(by_r[rn]):
                    chosen.append(by_r[rn][round_idx])
            round_idx += 1

        for item in chosen:
            audit_sample.append({
                "sample_id": f"AUD-{sid:03d}",
                **item,
                "manual_label": "UNREVIEWED",
                "fp_reason": "",
            })
            sid += 1

    # Assemble full summary JSON
    rule_summary = {}
    for rid in sorted(RULES.keys()):
        spec = RULES[rid]
        rule_summary[rid] = {
            "name": spec.name,
            "pillar": spec.pillar,
            "severity": spec.severity,
            "cwe_or_tag": spec.cwe_or_tag,
            "total_instances": rule_instance_counts[rid],
            "repos_affected": rule_repo_counts[rid],
            "repos_affected_pct": round(100.0 * rule_repo_counts[rid] / max(1, n_repos), 1),
        }

    pillar_summary = {}
    for pname in sorted({r.pillar for r in RULES.values()}):
        pillar_summary[pname] = {
            "total_instances": pillar_instance_counts[pname],
            "repos_affected": pillar_repo_counts[pname],
            "repos_affected_pct": round(100.0 * pillar_repo_counts[pname] / max(1, n_repos), 1),
        }

    study_out = {
        "study_tag": args.tag,
        "corpus_summary": {
            "total_repositories": n_repos,
            "total_stars": int(stars_arr.sum()),
            "median_stars": float(np.median(stars_arr)),
            "max_stars": int(stars_arr.max()),
            "min_stars": int(stars_arr.min()),
            "total_production_py_files": total_files,
            "total_skipped_test_files": total_skipped_tests,
            "total_loc": total_loc,
            "total_scan_ms": round(total_scan_ms, 2),
            "overall_loc_per_sec": round(total_loc / max(1e-6, total_scan_ms / 1000.0), 1),
            "parser_crashes": total_crashes,
            "syntax_errors_skipped": total_syntax_errors,
            "total_findings": int(sum(rule_instance_counts.values())),
            "repos_with_any_finding": repos_with_any,
            "repos_with_any_finding_pct": round(100.0 * repos_with_any / max(1, n_repos), 1),
            "repos_failing_ci_gate": repos_failing_ci,
            "repos_failing_ci_gate_pct": round(100.0 * repos_failing_ci / max(1, n_repos), 1),
            "repos_with_critical": repos_with_critical,
            "repos_with_critical_pct": round(100.0 * repos_with_critical / max(1, n_repos), 1),
            "severity_totals": dict(sev_instance_counts),
            "median_findings_per_kloc": round(float(np.median(dens_arr)), 3),
            "mean_findings_per_kloc": round(float(np.mean(dens_arr)), 3),
        },
        "by_rule": rule_summary,
        "by_pillar": pillar_summary,
        "statistical_tests": {
            "spearman_stars_vs_density": {"rho": round(float(rho_stars_dens), 4), "p": float(p_stars_dens)},
            "spearman_stars_vs_total_findings": {"rho": round(float(rho_stars_total), 4), "p": float(p_stars_total)},
            "spearman_loc_vs_total_findings": {"rho": round(float(rho_loc_total), 4), "p": float(p_loc_total)},
            "spearman_stars_vs_critical": {"rho": round(float(rho_stars_crit), 4), "p": float(p_stars_crit)},
            "flagship_q75_threshold_stars": q75,
            "flagship_median_density": round(float(np.median([r["findings_per_kloc"] for r in flagship])), 3),
            "non_flagship_median_density": round(float(np.median([r["findings_per_kloc"] for r in others])), 3),
            "mannwhitney_flagship_vs_others_density": {"U": float(mw_dens_stat), "p": float(mw_dens_p)},
            "temporal_legacy_vs_modern": temporal_tests,
        },
        "repositories": per_repo_records,
    }

    out_json = RESULTS_DIR / f"github_mining_study_{args.tag}.json"
    out_json.write_text(json.dumps(study_out, indent=2), encoding="utf-8")

    # Always also save CSV & stratified sample for current run
    csv_path = RESULTS_DIR / f"github_mining_repos_{args.tag}.csv"
    fieldnames = [
        "full_name", "stars", "forks", "license", "created_year", "pushed_year",
        "commit_sha", "py_files", "total_loc", "scan_ms", "total_findings",
        "findings_per_kloc", "critical", "high", "medium", "low",
        "clinical_trust_score", "ci_gate_status",
    ] + sorted(RULES.keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in per_repo_records:
            row = {k: r[k] for k in fieldnames if k in r}
            for rid in sorted(RULES.keys()):
                row[rid] = r["by_rule"].get(rid, 0)
            w.writerow(row)

    sample_path = RESULTS_DIR / f"wild_fp_audit_sample_{args.tag}.json"
    sample_path.write_text(json.dumps(audit_sample, indent=2), encoding="utf-8")

    cs = study_out["corpus_summary"]
    print("\n" + "=" * 72)
    print(f"MINING STUDY ({args.tag}) COMPLETE")
    print(f"  Repositories  : {cs['total_repositories']} (Total ★{cs['total_stars']:,}, Median ★{cs['median_stars']:.0f})")
    print(f"  Code Audited  : {cs['total_production_py_files']:,} .py files | {cs['total_loc']:,} LOC | {cs['total_scan_ms']/1000:.2f} s ({cs['overall_loc_per_sec']:,.0f} LOC/s) | {cs['parser_crashes']} crashes")
    print(f"  Findings      : {cs['total_findings']:,} total | CI FAIL: {cs['repos_failing_ci_gate']}/{n_repos} ({cs['repos_failing_ci_gate_pct']}%) | CRITICAL repos: {cs['repos_with_critical']}/{n_repos} ({cs['repos_with_critical_pct']}%)")
    print("  Per-Rule Prevalence (% of repos):")
    for rid, info in rule_summary.items():
        print(f"    {rid} [{info['severity']:8s}] {info['repos_affected']:2d}/{n_repos} ({info['repos_affected_pct']:5.1f}%) | {info['total_instances']:5d} instances | {info['name']}")
    print(f"  Stratified Manual Audit Sample: {len(audit_sample)} findings -> {sample_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
