#!/usr/bin/env python3
"""Reproducible GitHub Mining Study — Stage 1: Strict Medical Image Segmentation
Corpus Discovery & Shallow Cloning (MedSegMine-50).

Enforces strict MSR/ICSE construct validity:
  1. Searches GitHub in name/description/topics only (avoiding README keyword noise).
  2. Requires BOTH a clinical/medical imaging keyword AND a segmentation keyword
     in repository metadata (name + description + topics).
  3. Excludes forks, awesome/paper-only lists, and non-PyTorch repos.
  4. Shallow-clones top 50 verified PyTorch repos (>= 50 stars) and pins HEAD SHA.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CACHE_DIR = Path(os.environ.get("MEDSEGGUARD_MINING_CACHE", str(Path.home() / ".cache" / "medsegguard_mining")))

QUERIES = [
    'medical segmentation in:name,description language:Python stars:>=50 fork:false',
    'topic:medical-image-segmentation language:Python stars:>=50 fork:false',
    'nnunet OR monai OR medsam OR transunet in:name,description language:Python stars:>=50 fork:false',
    'brats OR polyp OR tumor OR organ segmentation in:name,description language:Python stars:>=50 fork:false',
    'mri OR ct OR ultrasound OR pathology segmentation in:name,description language:Python stars:>=50 fork:false',
    'biomedical OR retinal OR cardiac OR brain unet in:name,description language:Python stars:>=50 fork:false',
]

MEDICAL_WORD_PATTERNS = [
    r"\bmedical\b", r"\bbiomedical\b", r"\bclinical\b", r"\bradiology\b",
    r"\bpathology\b", r"\bhistopathology\b", r"\bmri\b", r"\bct\b", r"\bdicom\b",
    r"\bnifti\b", r"\bbrats\b", r"\blits\b", r"\bisic\b", r"\bpolyp\b",
    r"\bretinal\b", r"\bfundus\b", r"\bultrasound\b", r"\btumor\b", r"\btumour\b",
    r"\blesion\b", r"\borgan\b", r"\bbrain\b", r"\bliver\b", r"\blung\b",
    r"\bcardiac\b", r"\bnuclei\b", r"\bnnunet\b", r"\bmonai\b", r"\bmedsam\b",
    r"\bmedsam2\b", r"\btotalsegmentator\b", r"\bskin\b", r"\bspine\b",
    r"\bprostate\b", r"\babdomen\b", r"\bendoscop\w*", r"\bcolonoscop\w*",
    r"\bacdc\b", r"\bsynapse\b", r"\bkits\b", r"\bamos\b", r"\bx-ray\b",
    r"\bxray\b", r"\bchest\b", r"\bpancreas\b", r"\bkidney\b", r"\bbreast\b",
    r"\bdermoscopy\b", r"\bmicroscopy\b", r"\bcellpose\b", r"\bcells?\b",
    r"\banatomy\b", r"\bmedseg\w*", r"\bmednext\b", r"\bu-?mamba\b",
    r"\bvm-?unet\b", r"\btransunet\b", r"\bswin-?unet\b", r"\bssl4mis\b",
    r"\bmedicalnet\b", r"\bvoxelmorph\b", r"\bpranet\b", r"\bkvasir\b",
    r"\binnereye\b", r"\buniverseg\b", r"\bsegmamba\b", r"\bsegvol\b",
    r"\bstu-?net\b", r"\btransbts\b", r"\bunetr\b", r"\bkiu-?net\b",
]
MEDICAL_RE = re.compile("|".join(MEDICAL_WORD_PATTERNS), re.IGNORECASE)

SEG_TERMS = (
    "seg", "unet", "u-net", "medsam", "mamba", "nnunet", "monai",
    "transunet", "mednext", "pranet", "mask", "delineation", "contour", "vnet",
)

EXCLUDE_SUBSTRINGS = (
    "awesome", "paper-list", "papers", "survey", "reading-list", "curriculum",
    "skills", "llm", "chatbot", "agent", "nlp", "text-", "speech", "audio",
    "autonomous-driving", "geospatial", "satellite", "point-cloud", "lidar",
    "yolo", "object-detection", "ocr", "detectron", "mmsegmentation", "maskrcnn",
    "yolact", "siammask", "camyla",
)

TARGET_REPOS = 50
MAX_REPO_SIZE_KB = 250_000


def is_medical_segmentation_repo(item: dict) -> bool:
    fn = item["full_name"].lower()
    desc = (item.get("description") or "").lower()
    topics = " ".join(item.get("topics") or []).lower()
    blob = f" {fn} {desc} {topics} "

    if any(bad in fn or bad in topics for bad in EXCLUDE_SUBSTRINGS):
        return False
    if "awesome" in desc and "framework" not in desc and "implementation" not in desc:
        return False

    has_med = bool(MEDICAL_RE.search(blob))
    has_seg = any(t in blob for t in SEG_TERMS)
    if not (has_med and has_seg):
        return False
    return True


def github_search(query: str, per_page: int = 50) -> List[dict]:
    url = (
        "https://api.github.com/search/repositories?"
        + urllib.parse.urlencode({"q": query, "sort": "stars", "order": "desc", "per_page": per_page})
    )
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "MedSegGuard-MiningStudy/1.1 (NUIST Academic Research)",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("items", [])


def has_pytorch_code(repo_dir: Path) -> bool:
    py_files = [
        p for p in repo_dir.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    ]
    if len(py_files) < 2:
        return False
    for p in py_files[:100]:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if re.search(r"^\s*(import\s+torch|from\s+torch)", txt, re.MULTILINE):
            return True
    return False


def shallow_clone(clone_url: str, dst: Path) -> str | None:
    if not dst.exists():
        cmd = ["git", "clone", "--depth", "1", "--single-branch", "--quiet", clone_url, str(dst)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0:
            return None
    sha_res = subprocess.run(
        ["git", "-C", str(dst), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return sha_res.stdout.strip() if sha_res.returncode == 0 else None


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    candidates: Dict[str, dict] = {}
    for idx, q in enumerate(QUERIES, 1):
        print(f"[Search {idx}/{len(QUERIES)}] {q}")
        items = github_search(q, per_page=50)
        for it in items:
            fn = it["full_name"]
            if it.get("fork") or it.get("disabled"):
                continue
            if it.get("size", 0) > MAX_REPO_SIZE_KB:
                continue
            if not is_medical_segmentation_repo(it):
                continue
            if fn not in candidates:
                candidates[fn] = {
                    "full_name": fn,
                    "html_url": it["html_url"],
                    "clone_url": it["clone_url"],
                    "stars": it["stargazers_count"],
                    "forks": it["forks_count"],
                    "size_kb": it["size"],
                    "created_at": it["created_at"],
                    "pushed_at": it["pushed_at"],
                    "default_branch": it.get("default_branch", "main"),
                    "license": (it.get("license") or {}).get("spdx_id") or "NONE",
                    "topics": it.get("topics", []),
                    "description": (it.get("description") or "")[:240],
                }
        time.sleep(2.0)

    ranked = sorted(candidates.values(), key=lambda r: r["stars"], reverse=True)
    print(f"Discovered {len(ranked)} strictly verified medical-segmentation candidates. Shallow-cloning top {TARGET_REPOS} PyTorch repos...")

    verified: List[dict] = []
    skipped: List[dict] = []

    for meta in ranked:
        if len(verified) >= TARGET_REPOS:
            break
        safe_dir = CACHE_DIR / meta["full_name"].replace("/", "__")
        try:
            sha = shallow_clone(meta["clone_url"], safe_dir)
        except Exception as exc:
            skipped.append({"full_name": meta["full_name"], "reason": f"clone_error: {exc}"})
            continue
        if not sha:
            skipped.append({"full_name": meta["full_name"], "reason": "clone_failed"})
            continue
        if not has_pytorch_code(safe_dir):
            skipped.append({"full_name": meta["full_name"], "reason": "no_pytorch_source"})
            continue

        verified.append({**meta, "commit_sha": sha, "local_dir_name": safe_dir.name})
        print(f"  [{len(verified):02d}/{TARGET_REPOS}] {meta['full_name']:44s} ★{meta['stars']:5d}  sha={sha[:10]}")

    manifest = {
        "study_name": "MedSegMine-50 (Strict PyTorch Medical Image Segmentation GitHub Corpus)",
        "queries": QUERIES,
        "selection_criteria": {
            "search_scope": "name, description, topics (strict — excludes README noise)",
            "language": "Python",
            "non_fork": True,
            "min_stars": 50,
            "max_size_kb": MAX_REPO_SIZE_KB,
            "domain_gate": "medical/clinical imaging term AND segmentation term in metadata",
            "verified_pytorch_import": True,
            "target_count": TARGET_REPOS,
        },
        "total_candidates_discovered": len(ranked),
        "total_verified_repos": len(verified),
        "total_skipped": len(skipped),
        "repositories": verified,
        "skipped_log": skipped[:40],
    }
    out_path = RESULTS_DIR / "github_mining_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSUCCESS: Saved strict medical-segmentation {len(verified)}-repo manifest -> {out_path}")


if __name__ == "__main__":
    main()
