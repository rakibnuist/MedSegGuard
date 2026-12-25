"""Browser-ready pure-Python subset of MedSegGuard."""
from .rules import RULES, RuleSpec, Finding
from .static_analyzer import analyze_source
from .aibom import generate_med_aibom_from_source, render_html_string
