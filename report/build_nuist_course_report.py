#!/usr/bin/env python3
"""Build the official NUIST Computer Software Progress (2026) Course Report in BOTH:
  1. Print-ready PDF (WeasyPrint, exact Times New Roman, 1.25x line spacing, exact TOC page numbers)
  2. Editable Word DOCX (python-docx, WPS Office / MS Word ready, identical NUIST template layout)

Strictly enforces every layout requirement from Prof. Ling Tan's (谈玲) course report template:
  - Cover Page: Authentic red NUIST calligraphy logo + Computer Software Progress / Course Report + metadata
  - Outline Page: Complete hierarchical outline with dot leaders and synced Arabic page numbers
  - Body Page 1: Centered 16pt Bold Title (三号), Name, Affiliation, Abstract (150-300 words),
                 Keywords (3-5, 10.5pt/五号), 1.25x line spacing, Times New Roman, >= 4,000 words
  - Required Sections: Frontier Research, Own Project (MedSegGuard), Testing & Performance Analysis,
                       GitHub Mining Study (MedSegMine-50), Conclusions, GitHub Link BEFORE References,
                       References, and Appendix A with Core Source Codes.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf
import weasyprint
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from report.nuist_report_content import (
    ABSTRACT_TEXT,
    KEYWORDS,
    METADATA,
    REFERENCES,
    build_sections,
    count_manuscript_words,
    load_all_metrics,
    load_appendix_code_listings,
)

REPORT_DIR = ROOT / "report"
LOGO_PNG = REPORT_DIR / "nuist_logo.png"
BASE_NAME = "NUIST_Computer_Software_Progress_Course_Report_202651200012_Abdullah_Al_Rakib"
OUT_PDF = REPORT_DIR / f"{BASE_NAME}.pdf"
OUT_DOCX = REPORT_DIR / f"{BASE_NAME}.docx"


def collect_toc_entries(sections: List[dict], appendix_listings: List[Tuple[str, str]]) -> List[dict]:
    entries = []
    for sec in sections:
        entries.append({"id": sec["id"], "level": 1, "label": f"{sec['num']}{sec['title']}"})
        for blk in sec["blocks"]:
            if blk["type"] == "h2":
                entries.append({"id": blk["id"], "level": 2, "label": f"{blk['num']} {blk['title']}"})
    entries.append({"id": "sec_refs", "level": 1, "label": "References"})
    entries.append({"id": "sec_appa", "level": 1, "label": "Appendix A: Core Source Codes of MedSegGuard v1.1"})
    for idx, (title, _) in enumerate(appendix_listings, 1):
        entries.append({"id": f"appa_{idx}", "level": 2, "label": title})
    return entries


# =============================================================================
# 1. WEASYPRINT PDF BUILDER (Times New Roman, 1.25x spacing, exact page numbers)
# =============================================================================
def build_pdf(
    sections: List[dict],
    appendix_listings: List[Tuple[str, str]],
    toc_entries: List[dict],
) -> Dict[str, int]:
    """Two-pass WeasyPrint PDF builder guaranteeing:
    - Single-page Outline (PDF p.2) with crisp dot leaders & zero text overlap
    - Exact 1-based body page numbers starting at '1' on Body Page 1 (PDF p.3)
    - 100% synced Outline page numbers (returned for DOCX Outline parity).
    """

    def esc(s: str) -> str:
        return html.escape(s)

    # Build Body Sections HTML once
    body_chunks: List[str] = []
    for sec in sections:
        body_chunks.append(f'<h1 id="{sec["id"]}" class="sec-h1">{esc(sec["num"])}{esc(sec["title"])}</h1>')
        for blk in sec["blocks"]:
            bt = blk["type"]
            if bt == "h2":
                body_chunks.append(f'<h2 id="{blk["id"]}" class="sec-h2">{esc(blk["num"])} {esc(blk["title"])}</h2>')
            elif bt == "h3":
                body_chunks.append(f'<h3 id="{blk["id"]}" class="sec-h3">{esc(blk["num"])} {esc(blk["title"])}</h3>')
            elif bt == "p":
                body_chunks.append(f'<p class="body-p">{esc(blk["text"])}</p>')
            elif bt == "bullets":
                items_html = "".join(
                    f'<li><b>{esc(h)}</b> {esc(d)}</li>' for h, d in blk["items"]
                )
                body_chunks.append(f'<ul class="body-ul">{items_html}</ul>')
            elif bt == "table":
                widths = blk.get("col_widths") or [100 / len(blk["headers"])] * len(blk["headers"])
                colgroup = "".join(f'<col style="width:{w}%"/>' for w in widths)
                ths = "".join(f'<th>{esc(h)}</th>' for h in blk["headers"])
                trs = []
                for row in blk["rows"]:
                    hl = ' class="hl-row"' if ("MedSegGuard-Full" in row[0] or "AMP-FP16" in row[0]) else ""
                    tds = "".join(f'<td>{esc(c)}</td>' for c in row)
                    trs.append(f'<tr{hl}>{tds}</tr>')
                body_chunks.append(
                    f'<div class="tbl-wrap">'
                    f'<div class="tbl-cap"><b>Table {blk["num"]}.</b> {esc(blk["caption"])}</div>'
                    f'<table class="acad-tbl"><colgroup>{colgroup}</colgroup>'
                    f'<thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'
                    f'</div>'
                )
            elif bt == "figure":
                fig_uri = Path(blk["path"]).resolve().as_uri()
                body_chunks.append(
                    f'<figure class="fig-wrap">'
                    f'<img src="{fig_uri}" alt="Figure {blk["num"]}"/>'
                    f'<figcaption><b>Fig. {blk["num"]}.</b> {esc(blk["caption"])}</figcaption>'
                    f'</figure>'
                )

    # References Section
    refs_html = "".join(f'<p class="ref-p">{esc(r)}</p>' for r in REFERENCES)
    body_chunks.append(f'<h1 id="sec_refs" class="sec-h1">References</h1>{refs_html}')

    # Appendix A (Fresh page after References)
    app_chunks = [
        '<div class="page-break"></div>',
        '<h1 id="sec_appa" class="sec-h1">Appendix A: Core Source Codes of MedSegGuard v1.1</h1>',
        '<p class="body-p">To satisfy the course report source-code archival requirement while keeping '
        'listings readable, Appendix A presents the core verified Python modules of MedSegGuard v1.1: '
        '(A.1) the 12-rule clinical defect catalog, (A.2) the two-pass AST and intra-procedural dataflow '
        'taint engine, (A.3) the five-probe PyTorch Dynamic Metamorphic Oracle and CUDA/CPU Green Profiler, '
        'and (A.4) the CycloneDX-Lite MedAIBOM manifest builder and CI/CD CLI gate. The complete 100%-reproducible '
        f'repository (including benchmark generators, 20 unit tests, Live Studio, and mining scripts) is archived at '
        f'{esc(METADATA["github_url"])}.</p>',
    ]
    for idx, (title, code_text) in enumerate(appendix_listings, 1):
        numbered = "\n".join(f"{i:3d} | {ln}" for i, ln in enumerate(code_text.splitlines(), 1))
        app_chunks.append(
            f'<h2 id="appa_{idx}" class="sec-h2">{esc(title)}</h2>'
            f'<pre class="code-listing">{esc(numbered)}</pre>'
        )

    logo_uri = LOGO_PNG.resolve().as_uri()
    body_html_str = "".join(body_chunks)
    app_html_str = "".join(app_chunks)

    def render_html(page_map: Dict[str, int] | None) -> str:
        toc_rows_html = []
        for ent in toc_entries:
            cls = "toc-l1" if ent["level"] == 1 else "toc-l2"
            pg_str = str(page_map.get(ent["id"], 1)) if page_map else "00"
            toc_rows_html.append(
                f'<div class="toc-row {cls}">'
                f'<a class="toc-lbl" href="#{ent["id"]}">{esc(ent["label"])}</a>'
                f'<span class="toc-ldr"><span class="toc-dotline"></span></span>'
                f'<a class="toc-pg" href="#{ent["id"]}">{pg_str}</a>'
                f'</div>'
            )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{esc(METADATA["title"])}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 25.4mm 28mm 25.4mm 28mm;
  }}
  @page cover {{
    margin: 26mm 28mm 24mm 28mm;
    @bottom-center {{ content: none; }}
  }}
  @page toc {{
    margin: 24mm 26mm 24mm 26mm;
    @bottom-center {{ content: none; }}
  }}
  @page body {{
    margin: 25.4mm 28mm 25.4mm 28mm;
    @bottom-center {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Times New Roman", "Noto Serif CJK SC", serif;
    font-size: 10.5pt;
    line-height: 1.25;
    color: #000000;
  }}

  /* ===== COVER PAGE (Matches NUIST Official Template Page 2) ===== */
  .cover-page {{
    page: cover;
    display: flex;
    flex-direction: column;
    align-items: center;
    min-height: 242mm;
  }}
  .nuist-logo {{
    width: 112mm;
    height: auto;
    margin-top: 12mm;
    margin-bottom: 14mm;
  }}
  .cover-course {{
    font-size: 22pt;
    font-weight: 700;
    text-align: center;
    margin: 0 0 6mm 0;
    letter-spacing: 0.2pt;
  }}
  .cover-type {{
    font-size: 32pt;
    font-weight: 700;
    text-align: center;
    margin: 0 0 24mm 0;
  }}
  .cover-meta-tbl {{
    width: 134mm;
    border-collapse: collapse;
    font-size: 13.5pt;
    line-height: 1.5;
  }}
  .cover-meta-tbl td {{
    padding: 5.5pt 4pt;
    vertical-align: bottom;
  }}
  .cover-meta-tbl td.lbl {{
    width: 34mm;
    text-align: left;
    white-space: nowrap;
    font-weight: 400;
  }}
  .cover-meta-tbl td.lbl-top {{
    vertical-align: top;
    padding-top: 6pt;
  }}
  .cover-meta-tbl td.val {{
    border-bottom: 0.9pt solid #000000;
    text-align: center;
    padding-bottom: 3pt;
  }}
  .cover-meta-tbl td.val.title-val {{
    font-size: 11.8pt;
    line-height: 1.35;
    text-align: left;
    padding-left: 6pt;
  }}
  .cover-meta-tbl td.val.school-val {{
    font-size: 11.5pt;
    line-height: 1.3;
  }}
  .cover-date {{
    margin-top: auto;
    padding-top: 20mm;
    font-size: 13.5pt;
    text-align: center;
    letter-spacing: 1pt;
  }}

  /* ===== OUTLINE PAGE (Strictly 1 Page, Zero Overlap Dot Leaders) ===== */
  .toc-page {{
    page: toc;
  }}
  .toc-title {{
    font-size: 16pt;
    font-weight: 400;
    text-align: center;
    margin: 0 0 8mm 0;
  }}
  .toc-row {{
    display: table;
    width: 100%;
    line-height: 1.2;
  }}
  .toc-l1 {{
    font-size: 10.2pt;
    font-weight: 700;
    margin-top: 5pt;
    margin-bottom: 1.5pt;
  }}
  .toc-l2 {{
    font-size: 9.3pt;
    font-weight: 400;
    padding-left: 14pt;
    margin-top: 1.4pt;
    margin-bottom: 1.4pt;
  }}
  .toc-lbl {{
    display: table-cell;
    white-space: nowrap;
    text-decoration: none;
    color: #000000;
    padding-right: 4pt;
  }}
  .toc-ldr {{
    display: table-cell;
    width: 100%;
    vertical-align: bottom;
    padding-bottom: 2.5pt;
  }}
  .toc-dotline {{
    display: block;
    width: 100%;
    border-bottom: 0.85pt dotted #444444;
  }}
  .toc-pg {{
    display: table-cell;
    white-space: nowrap;
    text-align: right;
    text-decoration: none;
    color: #000000;
    padding-left: 4pt;
    font-weight: inherit;
  }}

  /* ===== BODY PAGES (Matches NUIST Template Page 4 — Times New Roman, 1.25x) ===== */
  .body-section {{
    page: body;
  }}
  .paper-title {{
    font-size: 16pt;       /* Chinese number three (三号) = 16pt, Center, Bold */
    font-weight: 700;
    text-align: center;
    line-height: 1.25;
    margin: 0 0 6pt 0;
  }}
  .paper-author {{
    font-size: 10.5pt;
    text-align: center;
    margin: 0 0 2.5pt 0;
  }}
  .paper-affil {{
    font-size: 9.5pt;
    text-align: center;
    margin: 0 0 11pt 0;
  }}
  .meta-block {{
    font-size: 10.5pt;     /* Chinese size five (五号) = 10.5pt */
    line-height: 1.25;
    text-align: justify;
    margin: 0 0 6pt 0;
  }}
  .meta-block.kw {{
    margin-bottom: 13pt;
  }}

  /* Headings */
  h1.sec-h1 {{
    font-size: 14pt;       /* First-level heading: Bold */
    font-weight: 700;
    text-align: left;
    line-height: 1.25;
    margin: 14pt 0 6pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h2.sec-h2 {{
    font-size: 12pt;       /* Second-level heading: Bold */
    font-weight: 700;
    text-align: left;
    line-height: 1.25;
    margin: 10pt 0 4.5pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h3.sec-h3 {{
    font-size: 10.5pt;     /* Three-level heading: Top grid (flush left), size five (10.5pt), Bold */
    font-weight: 700;
    text-align: left;
    line-height: 1.25;
    margin: 8pt 0 3.5pt 0;
    page-break-after: avoid;
    break-after: avoid;
  }}

  p.body-p {{
    font-size: 10.5pt;
    line-height: 1.25;
    text-align: justify;
    text-indent: 2em;
    margin: 0 0 5pt 0;
    orphans: 2;
    widows: 2;
  }}

  ul.body-ul {{
    margin: 3pt 0 7pt 0;
    padding-left: 22pt;
    font-size: 10.5pt;
    line-height: 1.25;
    text-align: justify;
  }}
  ul.body-ul li {{
    margin-bottom: 3.5pt;
  }}

  /* Tables (Three-line Academic Booktabs Style) */
  .tbl-wrap {{
    margin: 9pt 0 10pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .tbl-cap {{
    font-size: 9.5pt;
    line-height: 1.25;
    text-align: center;
    margin-bottom: 4pt;
  }}
  table.acad-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
    line-height: 1.22;
    border-top: 1.3pt solid #000000;
    border-bottom: 1.3pt solid #000000;
  }}
  table.acad-tbl thead {{
    display: table-header-group;
  }}
  table.acad-tbl th {{
    font-weight: 700;
    text-align: left;
    padding: 4pt 4.5pt;
    border-bottom: 0.8pt solid #000000;
    background: #F4F6FA;
  }}
  table.acad-tbl td {{
    padding: 3.5pt 4.5pt;
    vertical-align: top;
    border-bottom: 0.35pt solid #D8DEE9;
  }}
  table.acad-tbl tbody tr:last-child td {{
    border-bottom: none;
  }}
  table.acad-tbl tr.hl-row td {{
    font-weight: 700;
    background: #EEF7F5;
  }}

  /* Figures */
  figure.fig-wrap {{
    margin: 9pt 0 11pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.fig-wrap img {{
    max-width: 97%;
    max-height: 108mm;
    width: auto;
    height: auto;
    border: 0.4pt solid #CBD5E1;
  }}
  figure.fig-wrap figcaption {{
    font-size: 9.5pt;
    line-height: 1.25;
    text-align: justify;
    margin-top: 4pt;
    padding: 0 4mm;
  }}

  /* References */
  p.ref-p {{
    font-size: 9.8pt;
    line-height: 1.25;
    text-align: justify;
    padding-left: 20pt;
    text-indent: -20pt;
    margin: 0 0 3.5pt 0;
  }}

  /* Appendix A Source Codes */
  .page-break {{
    page-break-before: always;
    break-before: page;
  }}
  pre.code-listing {{
    font-family: "DejaVu Sans Mono", "Courier New", monospace;
    font-size: 6.8pt;
    line-height: 1.2;
    background: #F8FAFC;
    border: 0.6pt solid #CBD5E1;
    border-left: 2.5pt solid #1E293B;
    padding: 6pt 7pt;
    margin: 4pt 0 10pt 0;
    white-space: pre-wrap;
    word-break: break-word;
    color: #0F172A;
  }}
</style>
</head>
<body>

  <!-- PAGE 1: OFFICIAL NUIST COVER PAGE -->
  <section class="cover-page">
    <img class="nuist-logo" src="{logo_uri}" alt="Nanjing University of Information Science &amp; Technology"/>
    <div class="cover-course">{esc(METADATA["course"])}</div>
    <div class="cover-type">{esc(METADATA["doc_type"])}</div>

    <table class="cover-meta-tbl">
      <tr><td class="lbl lbl-top">Title:</td><td class="val title-val">{esc(METADATA["title"])}</td></tr>
      <tr><td class="lbl">School:</td><td class="val school-val">{esc(METADATA["school"])}</td></tr>
      <tr><td class="lbl">Major:</td><td class="val">{esc(METADATA["major"])}</td></tr>
      <tr><td class="lbl">Name:</td><td class="val">{esc(METADATA["name_full"])}</td></tr>
      <tr><td class="lbl">Student ID:</td><td class="val">{esc(METADATA["student_id"])}</td></tr>
      <tr><td class="lbl">Tutor:</td><td class="val">{esc(METADATA["tutor"])}</td></tr>
    </table>

    <div class="cover-date">{esc(METADATA["date_zh"])}</div>
  </section>

  <!-- PAGE 2: OUTLINE (TABLE OF CONTENTS) -->
  <section class="toc-page">
    <div class="toc-title">Outline</div>
    {"".join(toc_rows_html)}
  </section>

  <!-- BODY PAGE 1 ONWARD -->
  <section class="body-section">
    <div id="body_start" class="paper-title">{esc(METADATA["title"])}</div>
    <div class="paper-author">{esc(METADATA["name_full"])}</div>
    <div class="paper-affil">{esc(METADATA["affiliation_full"])}</div>

    <p class="meta-block"><b>Abstract:</b> {esc(ABSTRACT_TEXT)}</p>
    <p class="meta-block kw"><b>Keywords:</b> {esc("; ".join(KEYWORDS))}</p>

    {body_html_str}
    {app_html_str}
  </section>

</body>
</html>
"""

    def extract_anchor_pages(wp_doc) -> Tuple[int, Dict[str, int]]:
        anchor_to_pdf_idx: Dict[str, int] = {}
        for pi, pg in enumerate(wp_doc.pages):
            for aid in pg.anchors:
                if aid not in anchor_to_pdf_idx:
                    anchor_to_pdf_idx[aid] = pi
        body_start_idx = anchor_to_pdf_idx["body_start"]
        page_map = {
            ent["id"]: (anchor_to_pdf_idx[ent["id"]] - body_start_idx) + 1
            for ent in toc_entries
        }
        return body_start_idx, page_map

    # Pass 1: Measure exact anchor page indices directly from WeasyPrint layout engine
    doc_pass1 = weasyprint.HTML(string=render_html(None), base_url=str(ROOT)).render()
    body_start_idx, heading_pages = extract_anchor_pages(doc_pass1)
    assert body_start_idx == 2, f"Expected 1-page Cover + 1-page Outline (body_start_idx=2), got {body_start_idx}"

    # Pass 2: Render final PDF with exact synced Outline page numbers
    doc_pass2 = weasyprint.HTML(string=render_html(heading_pages), base_url=str(ROOT)).render()
    body_start_idx_2, heading_pages_2 = extract_anchor_pages(doc_pass2)
    assert body_start_idx_2 == 2 and heading_pages_2 == heading_pages, "Pass 2 pagination drifted!"

    raw_pdf_bytes = doc_pass2.write_pdf()

    # Stamp crisp bottom-center Arabic body page numbers (1, 2, 3, ...) in real Times New Roman
    # starting strictly on Body Page 1 (PDF index 2), leaving Cover (p.1) and Outline (p.2) unnumbered.
    pdf = pymupdf.open(stream=raw_pdf_bytes, filetype="pdf")
    tnr_font_path = "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"
    use_ttf = Path(tnr_font_path).exists()
    total_pdf_pages = len(pdf)
    for pi in range(body_start_idx_2, total_pdf_pages):
        body_num = (pi - body_start_idx_2) + 1
        page = pdf[pi]
        pw, ph = page.rect.width, page.rect.height
        footer_rect = pymupdf.Rect(0, ph - 46, pw, ph - 26)
        if use_ttf:
            page.insert_font(fontname="TNR", fontfile=tnr_font_path)
            page.insert_textbox(
                footer_rect,
                str(body_num),
                fontsize=10.0,
                fontname="TNR",
                color=(0, 0, 0),
                align=pymupdf.TEXT_ALIGN_CENTER,
            )
        else:
            page.insert_textbox(
                footer_rect,
                str(body_num),
                fontsize=10.0,
                fontname="tiro",
                color=(0, 0, 0),
                align=pymupdf.TEXT_ALIGN_CENTER,
            )

    pdf.save(str(OUT_PDF), garbage=4, deflate=True)
    pdf.close()

    # Final automated integrity check on the saved PDF
    chk = pymupdf.open(str(OUT_PDF))
    assert "Abstract:" in chk[2].get_text(), "Body Page 1 must be PDF page 3!"
    p3_lines = [ln.strip() for ln in chk[2].get_text().splitlines() if ln.strip()]
    assert p3_lines[-1] == "1", f"Expected Body Page 1 footer '1', got {p3_lines[-1]!r}"
    for ent in toc_entries:
        target_pdf_idx = body_start_idx_2 + heading_pages_2[ent["id"]] - 1
        assert 2 <= target_pdf_idx < len(chk), f"Invalid TOC target for {ent['id']}"
    chk.close()

    print(
        f"SUCCESS: Built NUIST Course Report PDF -> {OUT_PDF} "
        f"({total_pdf_pages} total pages; Cover=1, Outline=1, Body+Appendix={total_pdf_pages - 2} pages, "
        f"Body numbering verified 1..{total_pdf_pages - 2})"
    )
    return heading_pages_2


# =============================================================================
# 2. PYTHON-DOCX BUILDER (Editable Word/WPS Document Matching Exact Template)
# =============================================================================
def _set_run_font(run, name: str = "Times New Roman", size_pt: float = 10.5, bold: bool = False,
                  italic: bool = False, color: Tuple[int, int, int] = (0, 0, 0), ea_font: str = "SimSun"):
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:cs"), name)
    rfonts.set(qn("w:eastAsia"), ea_font)


def _set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is not None:
            tcBorders.remove(el)
        if spec is not None:
            b = OxmlElement(f"w:{edge}")
            b.set(qn("w:val"), spec.get("val", "single"))
            b.set(qn("w:sz"), str(spec.get("sz", 6)))
            b.set(qn("w:space"), "0")
            b.set(qn("w:color"), spec.get("color", "000000"))
            tcBorders.append(b)


def _set_cell_shading(cell, fill_hex: str):
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def _set_cell_margins(cell, top=55, bottom=55, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for edge, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_page_number_footer(section, start_at: int = 1):
    # Reset page number to start_at
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:start"), str(start_at))

    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    _set_run_font(run, "Times New Roman", 10.0)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


def build_docx(
    sections: List[dict],
    appendix_listings: List[Tuple[str, str]],
    toc_entries: List[dict],
    heading_pages: Dict[str, int],
) -> None:
    doc = Document()

    # Configure default Normal style -> Times New Roman, 10.5pt, 1.25x line spacing
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(4)

    def setup_a4(sec):
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.54)
        sec.bottom_margin = Cm(2.54)
        sec.left_margin = Cm(2.8)
        sec.right_margin = Cm(2.8)

    # ===== SECTION 1: COVER PAGE (No page number) =====
    s_cov = doc.sections[0]
    setup_a4(s_cov)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(18)

    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_after = Pt(28)
    p_logo.add_run().add_picture(str(LOGO_PNG), width=Cm(11.2))

    p_c = doc.add_paragraph()
    p_c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_c.paragraph_format.space_after = Pt(12)
    _set_run_font(p_c.add_run(METADATA["course"]), "Times New Roman", 22.0, bold=True)

    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_after = Pt(52)
    _set_run_font(p_t.add_run(METADATA["doc_type"]), "Times New Roman", 32.0, bold=True)

    # Centered metadata table matching Page 2 underlined layout
    meta_rows = [
        ("Title:", METADATA["title"]),
        ("School:", METADATA["school"]),
        ("Major:", METADATA["major"]),
        ("Name:", METADATA["name_full"]),
        ("Student ID:", METADATA["student_id"]),
        ("Tutor:", METADATA["tutor"]),
    ]
    mtbl = doc.add_table(rows=len(meta_rows), cols=2)
    mtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    mtbl.autofit = False
    for r_idx, (lbl, val) in enumerate(meta_rows):
        c0, c1 = mtbl.rows[r_idx].cells
        c0.width = Cm(3.4)
        c1.width = Cm(9.8)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.TOP if lbl == "Title:" else WD_ALIGN_VERTICAL.BOTTOM
        c1.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
        _set_cell_borders(c0, top={"val": "none"}, bottom={"val": "none"}, left={"val": "none"}, right={"val": "none"})
        _set_cell_borders(c1, top={"val": "none"}, bottom={"val": "single", "sz": 8, "color": "000000"}, left={"val": "none"}, right={"val": "none"})
        _set_cell_margins(c0, top=100, bottom=60, left=40, right=40)
        _set_cell_margins(c1, top=100, bottom=55, left=60, right=60)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.line_spacing = 1.25
        p0.paragraph_format.space_after = Pt(0)
        _set_run_font(p0.add_run(lbl), "Times New Roman", 13.5)
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT if lbl == "Title:" else WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.line_spacing = 1.25
        p1.paragraph_format.space_after = Pt(0)
        _set_run_font(p1.add_run(val), "Times New Roman", 11.5 if lbl in ("Title:", "School:") else 13.5)

    p_d = doc.add_paragraph()
    p_d.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_d.paragraph_format.space_before = Pt(64)
    _set_run_font(p_d.add_run(METADATA["date_zh"]), "Times New Roman", 13.5)

    # ===== SECTION 2: OUTLINE PAGE (No body page number) =====
    s_toc = doc.add_section(WD_SECTION.NEW_PAGE)
    setup_a4(s_toc)
    s_toc.footer.is_linked_to_previous = False

    p_ot = doc.add_paragraph()
    p_ot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ot.paragraph_format.space_after = Pt(12)
    _set_run_font(p_ot.add_run("Outline"), "Times New Roman", 16.0, bold=False)

    content_w_cm = 21.0 - 5.6  # 15.4 cm
    for ent in toc_entries:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.18
        p.paragraph_format.space_before = Pt(3.5 if ent["level"] == 1 else 0.5)
        p.paragraph_format.space_after = Pt(1.0)
        if ent["level"] == 2:
            p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(content_w_cm), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r_lbl = p.add_run(f"{ent['label']}\t{heading_pages.get(ent['id'], 1)}")
        _set_run_font(r_lbl, "Times New Roman", 10.2 if ent["level"] == 1 else 9.3, bold=(ent["level"] == 1))

    # ===== SECTION 3: MAIN REPORT BODY (Arabic page numbers starting at 1) =====
    s_body = doc.add_section(WD_SECTION.NEW_PAGE)
    setup_a4(s_body)
    _add_page_number_footer(s_body, start_at=1)

    # Title (16pt Bold, Centered), Name, Affiliation
    p_bt = doc.add_paragraph()
    p_bt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bt.paragraph_format.line_spacing = 1.25
    p_bt.paragraph_format.space_after = Pt(5)
    _set_run_font(p_bt.add_run(METADATA["title"]), "Times New Roman", 16.0, bold=True)

    p_ba = doc.add_paragraph()
    p_ba.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ba.paragraph_format.line_spacing = 1.25
    p_ba.paragraph_format.space_after = Pt(2)
    _set_run_font(p_ba.add_run(METADATA["name_full"]), "Times New Roman", 10.5)

    p_bf = doc.add_paragraph()
    p_bf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bf.paragraph_format.line_spacing = 1.25
    p_bf.paragraph_format.space_after = Pt(12)
    _set_run_font(p_bf.add_run(METADATA["affiliation_full"]), "Times New Roman", 9.5)

    # Abstract & Keywords (Size five = 10.5pt, 1.25x line spacing)
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.line_spacing = 1.25
    p_abs.paragraph_format.space_after = Pt(6)
    _set_run_font(p_abs.add_run("Abstract: "), "Times New Roman", 10.5, bold=True)
    _set_run_font(p_abs.add_run(ABSTRACT_TEXT), "Times New Roman", 10.5)

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.line_spacing = 1.25
    p_kw.paragraph_format.space_after = Pt(14)
    _set_run_font(p_kw.add_run("Keywords: "), "Times New Roman", 10.5, bold=True)
    _set_run_font(p_kw.add_run("; ".join(KEYWORDS)), "Times New Roman", 10.5)

    def add_h1(text: str):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_before = Pt(13)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.keep_with_next = True
        _set_run_font(p.add_run(text), "Times New Roman", 14.0, bold=True)

    def add_h2(text: str):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        _set_run_font(p.add_run(text), "Times New Roman", 12.0, bold=True)

    def add_h3(text: str):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_before = Pt(7)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        _set_run_font(p.add_run(text), "Times New Roman", 10.5, bold=True)

    def add_body_p(text: str):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.first_line_indent = Cm(0.74)  # ~2 characters
        p.paragraph_format.space_after = Pt(4.5)
        _set_run_font(p.add_run(text), "Times New Roman", 10.5)

    # Render All 7 Sections
    for sec in sections:
        add_h1(f"{sec['num']}{sec['title']}")
        for blk in sec["blocks"]:
            bt = blk["type"]
            if bt == "h2":
                add_h2(f"{blk['num']} {blk['title']}")
            elif bt == "h3":
                add_h3(f"{blk['num']} {blk['title']}")
            elif bt == "p":
                add_body_p(blk["text"])
            elif bt == "bullets":
                for head, desc in blk["items"]:
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p.paragraph_format.line_spacing = 1.25
                    p.paragraph_format.left_indent = Cm(0.75)
                    p.paragraph_format.first_line_indent = Cm(-0.35)
                    p.paragraph_format.space_after = Pt(3)
                    _set_run_font(p.add_run(f"•  {head} "), "Times New Roman", 10.5, bold=True)
                    _set_run_font(p.add_run(desc), "Times New Roman", 10.5)
            elif bt == "table":
                pcap = doc.add_paragraph()
                pcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pcap.paragraph_format.line_spacing = 1.25
                pcap.paragraph_format.space_before = Pt(8)
                pcap.paragraph_format.space_after = Pt(3)
                pcap.paragraph_format.keep_with_next = True
                _set_run_font(pcap.add_run(f"Table {blk['num']}. "), "Times New Roman", 9.5, bold=True)
                _set_run_font(pcap.add_run(blk["caption"]), "Times New Roman", 9.5)

                ncols = len(blk["headers"])
                tbl = doc.add_table(rows=1 + len(blk["rows"]), cols=ncols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                tbl.autofit = False
                widths = blk.get("col_widths") or [100 / ncols] * ncols
                col_cms = [content_w_cm * (w / 100.0) for w in widths]

                # Header row (three-line booktabs top & bottom)
                hdr_row = tbl.rows[0]
                trPr = hdr_row._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:tblHeader"))
                for ci, htxt in enumerate(blk["headers"]):
                    cell = hdr_row.cells[ci]
                    cell.width = Cm(col_cms[ci])
                    _set_cell_shading(cell, "F4F6FA")
                    _set_cell_borders(
                        cell,
                        top={"val": "single", "sz": 12, "color": "000000"},
                        bottom={"val": "single", "sz": 8, "color": "000000"},
                        left={"val": "none"},
                        right={"val": "none"},
                    )
                    _set_cell_margins(cell, top=45, bottom=45, left=55, right=55)
                    p = cell.paragraphs[0]
                    p.paragraph_format.line_spacing = 1.15
                    p.paragraph_format.space_after = Pt(0)
                    _set_run_font(p.add_run(htxt), "Times New Roman", 8.8, bold=True)

                for r_idx, rdata in enumerate(blk["rows"]):
                    row = tbl.rows[r_idx + 1]
                    is_last = r_idx == len(blk["rows"]) - 1
                    is_hl = "MedSegGuard-Full" in rdata[0] or "AMP-FP16" in rdata[0]
                    for ci, val in enumerate(rdata):
                        cell = row.cells[ci]
                        cell.width = Cm(col_cms[ci])
                        if is_hl:
                            _set_cell_shading(cell, "EEF7F5")
                        _set_cell_borders(
                            cell,
                            top={"val": "none"},
                            bottom={"val": "single", "sz": 12, "color": "000000"} if is_last else {"val": "single", "sz": 4, "color": "D8DEE9"},
                            left={"val": "none"},
                            right={"val": "none"},
                        )
                        _set_cell_margins(cell, top=40, bottom=40, left=55, right=55)
                        p = cell.paragraphs[0]
                        p.paragraph_format.line_spacing = 1.15
                        p.paragraph_format.space_after = Pt(0)
                        _set_run_font(p.add_run(val), "Times New Roman", 8.5, bold=is_hl)

                p_after = doc.add_paragraph()
                p_after.paragraph_format.space_after = Pt(4)

            elif bt == "figure":
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(7)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(blk["path"]), width=Cm(14.8))

                p_fc = doc.add_paragraph()
                p_fc.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p_fc.paragraph_format.line_spacing = 1.25
                p_fc.paragraph_format.left_indent = Cm(0.4)
                p_fc.paragraph_format.right_indent = Cm(0.4)
                p_fc.paragraph_format.space_after = Pt(8)
                _set_run_font(p_fc.add_run(f"Fig. {blk['num']}. "), "Times New Roman", 9.5, bold=True)
                _set_run_font(p_fc.add_run(blk["caption"]), "Times New Roman", 9.5)

    # References
    add_h1("References")
    for ref in REFERENCES:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.space_after = Pt(3)
        _set_run_font(p.add_run(ref), "Times New Roman", 9.8)

    # Appendix A (Fresh Page)
    doc.add_page_break()
    add_h1("Appendix A: Core Source Codes of MedSegGuard v1.1")
    add_body_p(
        "To satisfy the course report source-code archival requirement while preserving clear typography, "
        "Appendix A provides the core verified Python source modules of MedSegGuard v1.1: (A.1) the "
        "12-rule defect taxonomy, (A.2) the two-pass AST and intra-procedural dataflow taint engine, "
        "(A.3) the five-probe PyTorch Dynamic Metamorphic Oracle and CUDA/CPU Green Profiler, and "
        "(A.4) the CycloneDX-Lite MedAIBOM builder and CI/CD CLI gate. The full reproducible codebase "
        f"is archived at {METADATA['github_url']}."
    )
    for title, code_text in appendix_listings:
        add_h2(title)
        numbered = "\n".join(f"{i:3d} | {ln}" for i, ln in enumerate(code_text.splitlines(), 1))
        ctbl = doc.add_table(rows=1, cols=1)
        ctbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        ctbl.autofit = False
        cell = ctbl.rows[0].cells[0]
        cell.width = Cm(content_w_cm)
        _set_cell_shading(cell, "F8FAFC")
        _set_cell_borders(
            cell,
            top={"val": "single", "sz": 4, "color": "CBD5E1"},
            bottom={"val": "single", "sz": 4, "color": "CBD5E1"},
            left={"val": "single", "sz": 18, "color": "1E293B"},
            right={"val": "single", "sz": 4, "color": "CBD5E1"},
        )
        _set_cell_margins(cell, top=60, bottom=60, left=90, right=80)
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(0)
        _set_run_font(p.add_run(numbered), "Courier New", 6.8, color=(15, 23, 42))

    doc.save(str(OUT_DOCX))
    print(f"SUCCESS: Built NUIST Course Report DOCX -> {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    metrics = load_all_metrics()
    sections = build_sections(metrics)
    appendix_listings = load_appendix_code_listings()
    wc = count_manuscript_words(sections)

    assert 150 <= wc["abstract_words"] <= 300, f"Abstract word count out of 150-300 bounds: {wc['abstract_words']}"
    assert wc["body_words_excl_refs_appendix"] >= 4000, f"Body word count < 4000: {wc['body_words_excl_refs_appendix']}"

    print("=== WORD COUNT & TEMPLATE ASSERTIONS PASSED ===")
    print(f"  Abstract words                : {wc['abstract_words']} (requirement: 150–300)")
    print(f"  Keywords count                : {len(KEYWORDS)} (requirement: 3–5)")
    print(f"  Main body words (excl. refs)  : {wc['body_words_excl_refs_appendix']:,} (requirement: >= 4,000)")
    print(f"  Total words (incl. refs)      : {wc['total_excl_appendix']:,} (+ Appendix A source code)")

    toc_entries = collect_toc_entries(sections, appendix_listings)
    heading_pages = build_pdf(sections, appendix_listings, toc_entries)
    build_docx(sections, appendix_listings, toc_entries, heading_pages)


if __name__ == "__main__":
    main()
