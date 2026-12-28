"""MedSegGuard: Static–Dynamic Program Analysis, Clinical Data-Leakage Auditing,
and Supply-Chain Verification for PyTorch Medical Image Segmentation Pipelines.
"""

__version__ = "1.1.0"

from .rules import RULES, RuleSpec, Finding
from .static_analyzer import analyze_source, analyze_file, analyze_directory
from .aibom import (
    generate_med_aibom,
    generate_med_aibom_from_source,
    render_html_report,
    render_html_string,
)

__all__ = [
    "RULES",
    "RuleSpec",
    "Finding",
    "analyze_source",
    "analyze_file",
    "analyze_directory",
    "generate_med_aibom",
    "generate_med_aibom_from_source",
    "render_html_report",
    "render_html_string",
]
