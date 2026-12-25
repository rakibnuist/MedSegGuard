"""Zero-dependency local HTTP Studio & REST API server for MedSegGuard.

Run via:
    python -m medsegguard serve --port 8765

Serves the interactive MedSegGuard Live Studio (docs/) while providing
native local Python static auditing plus live PyTorch Dynamic Metamorphic
Oracle and CUDA/CPU Green Efficiency Profiling endpoints.
"""

from __future__ import annotations

import json
import mimetypes
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from .aibom import generate_med_aibom_from_source, render_html_string
from .rules import RULES
from .static_analyzer import analyze_source

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
BENCH_DIR = PROJECT_ROOT / "benchmarks" / "medsegbench_se"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
REPORT_PDF = PROJECT_ROOT / "report" / "MedSegGuard_Final_Course_Report.pdf"

CURATED_PRESETS = [
    {
        "id": "bug_12_breast_us",
        "label": "Defective Breast Ultrasound (3 CRITICAL)",
        "file": "bug_12_breast_us.py",
        "modality": "Breast Ultrasound (BUSI-style)",
        "tag": "CRITICAL",
        "description": "Contains patient-slice leakage (MSG-01), unsafe pickle.load CWE-502 (MSG-09), and cross-class double-sigmoid into BCEWithLogitsLoss (MSG-04).",
    },
    {
        "id": "bug_01_brain_mri",
        "label": "Defective Brain MRI (Leakage + VRAM OOM)",
        "file": "bug_01_brain_mri.py",
        "modality": "Brain Tumor MRI (BraTS-style)",
        "tag": "HIGH",
        "description": "Pre-split normalization leakage (MSG-02), missing eval()/no_grad() (MSG-05), and attached loss tensor autograd leak (MSG-11).",
    },
    {
        "id": "bug_05_retinal_fundus",
        "label": "Defective Retinal Fundus (Double-Sigmoid + FP32)",
        "file": "bug_05_retinal_fundus.py",
        "modality": "Retinal Vessel Fundus (DRIVE-style)",
        "tag": "CRITICAL",
        "description": "Double-sigmoid activation mismatch (MSG-04), missing no_grad() (MSG-05), autograd loss leak (MSG-11), and FP32-only CUDA loop (MSG-12).",
    },
    {
        "id": "bug_02_liver_ct",
        "label": "Defective Liver CT (NaN Dice + Unpinned Hub)",
        "file": "bug_02_liver_ct.py",
        "modality": "Abdominal Liver CT (LiTS-style)",
        "tag": "HIGH",
        "description": "Shuffled validation loader (MSG-03), unsmoothed Dice division-by-zero (MSG-06), and unpinned remote model download (MSG-10).",
    },
    {
        "id": "bug_34_colon_polyp",
        "label": "Stress Test: Indirect Dispatch (Static vs Dynamic)",
        "file": "bug_34_colon_polyp.py",
        "modality": "Colon Polyp Endoscopy (Kvasir-style)",
        "tag": "STRESS",
        "description": "Invokes sigmoid via a list-indexed function pointer to test intra-procedural limits—caught at runtime by our 5-probe Dynamic Metamorphic Oracle.",
    },
    {
        "id": "clean_04_colon_polyp",
        "label": "Clean Hard-Negative Control (0 False Positives)",
        "file": "clean_04_colon_polyp.py",
        "modality": "Colon Polyp Endoscopy (Hard-Negative)",
        "tag": "CLEAN",
        "description": "Proper GroupKFold patient split, raw logit head, smoothed Dice, nearest-neighbor masks, weights_only=True, AMP-FP16—trips Regex but passes MedSegGuard with 100/100.",
    },
]


def _torch_status() -> Dict[str, Any]:
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        return {
            "torch_available": True,
            "torch_version": torch.__version__,
            "cuda_available": cuda_ok,
            "cuda_device": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
        }
    except Exception:
        return {
            "torch_available": False,
            "torch_version": None,
            "cuda_available": False,
            "cuda_device": None,
        }


def _load_presets_payload() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for p in CURATED_PRESETS:
        fpath = BENCH_DIR / p["file"]
        if fpath.exists():
            items.append({**p, "code": fpath.read_text(encoding="utf-8", errors="ignore")})
    return items


def _build_demo_unet(variant: str = "clean"):
    import torch
    import torch.nn as nn

    class ConvBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class DemoMedUNet2D(nn.Module):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode
            self.e1 = ConvBlock(1, 16)
            self.e2 = ConvBlock(16, 32)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.d1 = ConvBlock(32, 16)
            self.head = nn.Conv2d(16, 1, 1)
            self.post_ops = [torch.sigmoid]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s1 = self.e1(x)
            b = self.e2(self.pool(s1))
            out = self.head(self.d1(torch.cat([self.up(b), s1], dim=1)))
            if self.mode == "double_sigmoid":
                return torch.sigmoid(out)
            if self.mode == "indirect_dispatch":
                return self.post_ops[0](out)
            return out

    return DemoMedUNet2D(variant)


def _run_live_oracle_and_green(variant: str = "clean", run_green: bool = True) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from .dynamic_oracle import profile_green_efficiency, run_metamorphic_oracle

    t0 = time.perf_counter()
    model = _build_demo_unet(variant)
    checks = run_metamorphic_oracle(
        model,
        input_shape=(2, 1, 128, 128),
        loss_fn=nn.BCEWithLogitsLoss(),
    )
    green_fp32 = None
    green_amp = None
    if run_green:
        green_fp32 = profile_green_efficiency(
            _build_demo_unet("clean"), input_shape=(4, 1, 128, 128), use_amp=False, iters=8
        ).to_dict()
        if torch.cuda.is_available():
            green_amp = profile_green_efficiency(
                _build_demo_unet("clean"), input_shape=(4, 1, 128, 128), use_amp=True, iters=8
            ).to_dict()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed_count = sum(1 for c in checks if c.passed)
    return {
        "variant": variant,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_ms": elapsed_ms,
        "passed_count": passed_count,
        "total_checks": len(checks),
        "overall_status": "PASS" if passed_count == len(checks) else "FAIL",
        "checks": [c.to_dict() for c in checks],
        "green_fp32": green_fp32,
        "green_amp": green_amp,
    }


def _analyze_payload(code: str, filename: str, mode: str, compare_modes: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    findings = analyze_source(code, filename, mode=mode)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    aibom = generate_med_aibom_from_source(code, filename, findings)
    html_report = render_html_string(aibom)

    comparison: Dict[str, Any] = {}
    if compare_modes:
        for m in ("full", "ast_syntax", "security_only", "regex"):
            mt0 = time.perf_counter()
            mf = analyze_source(code, filename, mode=m)
            melapsed = round((time.perf_counter() - mt0) * 1000.0, 3)
            comparison[m] = {
                "count": len(mf),
                "rules": sorted({f.rule_id for f in mf}),
                "elapsed_ms": melapsed,
            }

    return {
        "mode": mode,
        "filename": filename,
        "elapsed_ms": elapsed_ms,
        "aibom": aibom,
        "html_report": html_report,
        "mode_comparison": comparison,
    }


class MedSegGuardHandler(BaseHTTPRequestHandler):
    server_version = "MedSegGuardStudio/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep stdout clean during automated tests; quiet standard access logging
        if getattr(self.server, "verbose", False):  # type: ignore[attr-defined]
            super().log_message(fmt, *args)

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, f"Not found: {path.name}")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        if not ctype:
            ctype = "application/octet-stream"
        raw = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        req_path = parsed.path

        if req_path == "/api/health":
            self._send_json({"status": "ok", "runtime": "local-python", **_torch_status()})
            return

        if req_path == "/api/rules":
            self._send_json([asdict(r) for r in RULES.values()])
            return

        if req_path == "/api/presets":
            self._send_json(_load_presets_payload())
            return

        if req_path == "/api/experiments":
            exp_bundle = DOCS_DIR / "data" / "experiments.json"
            if exp_bundle.exists():
                self._send_json(json.loads(exp_bundle.read_text(encoding="utf-8")))
                return
            bench = json.loads((RESULTS_DIR / "benchmark_eval.json").read_text()) if (RESULTS_DIR / "benchmark_eval.json").exists() else {}
            gpu = json.loads((RESULTS_DIR / "clinical_gpu_experiments.json").read_text()) if (RESULTS_DIR / "clinical_gpu_experiments.json").exists() else {}
            self._send_json({"benchmark": bench, "clinical_gpu": gpu})
            return

        # Serve static files safely from docs/ (and direct shortcuts to figures/report)
        if req_path in ("/", ""):
            self._send_file(DOCS_DIR / "index.html")
            return

        rel = req_path.lstrip("/")
        if ".." in Path(rel).parts:
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden path")
            return

        candidate = DOCS_DIR / rel
        if candidate.exists() and candidate.is_file():
            self._send_file(candidate)
            return

        # Convenience fallbacks to project figures & report PDF
        if rel.startswith("assets/figures/"):
            self._send_file(FIGURES_DIR / Path(rel).name)
            return
        if rel == "assets/MedSegGuard_Final_Course_Report.pdf":
            self._send_file(REPORT_PDF)
            return

        self.send_error(HTTPStatus.NOT_FOUND, f"Unknown route: {req_path}")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        req_path = parsed.path

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 2_000_000:
                self._send_json({"error": "Payload too large (max 2 MB)"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON request: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if req_path == "/api/analyze":
            code = str(body.get("code", ""))
            filename = str(body.get("filename", "pipeline.py")) or "pipeline.py"
            mode = str(body.get("mode", "full"))
            if mode not in ("full", "ast_syntax", "security_only", "regex"):
                mode = "full"
            compare_modes = bool(body.get("compare_modes", True))
            self._send_json(_analyze_payload(code, filename, mode, compare_modes=compare_modes))
            return

        if req_path == "/api/oracle":
            if not _torch_status()["torch_available"]:
                self._send_json({"error": "PyTorch is not installed in this Python environment."}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            variant = str(body.get("variant", "clean"))
            if variant not in ("clean", "double_sigmoid", "indirect_dispatch"):
                variant = "clean"
            run_green = bool(body.get("run_green", True))
            try:
                self._send_json(_run_live_oracle_and_green(variant=variant, run_green=run_green))
            except Exception as exc:
                self._send_json({"error": f"Oracle execution error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self.send_error(HTTPStatus.NOT_FOUND, f"Unknown POST endpoint: {req_path}")


def create_server(host: str = "127.0.0.1", port: int = 8765, verbose: bool = True) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), MedSegGuardHandler)
    srv.verbose = verbose  # type: ignore[attr-defined]
    return srv


def run_server(host: str = "127.0.0.1", port: int = 8765) -> int:
    srv = create_server(host=host, port=port, verbose=True)
    ts = _torch_status()
    print(f"=== MedSegGuard Live Studio v1.0 ===")
    print(f"URL            : http://{host}:{port}")
    print(f"Static Engine  : Native Python AST + Intra-Procedural Taint (12 rules)")
    print(f"Dynamic Oracle : {'Enabled (' + str(ts['cuda_device']) + ', PyTorch ' + str(ts['torch_version']) + ')' if ts['torch_available'] else 'Unavailable (install torch)'}")
    print("Press Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MedSegGuard Live Studio.")
    finally:
        srv.server_close()
    return 0
