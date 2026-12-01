#!/usr/bin/env python3
"""Render the project report Markdown into a print-ready PDF using ReportLab.

Usage:
    python scripts/md_to_pdf.py docs/PROJECT_REPORT.md docs/PROJECT_REPORT.pdf

Supports: ATX headings, pipe tables, fenced code, bullet/numbered lists,
blockquotes, horizontal rules, bold, italics, inline code, and links.
Uses DejaVu fonts so arrows, em-dashes, micro signs and math symbols render.
"""
import html
import os
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, KeepTogether, NextPageTemplate, PageBreak,
    PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle,
)

ACCENT = colors.HexColor("#0F6E6C")
ACCENT_LIGHT = colors.HexColor("#E6F2F1")
DARK = colors.HexColor("#12232E")
GREY = colors.HexColor("#5A6970")

FONT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(sys.executable)),
    "Lib", "site-packages", "matplotlib", "mpl-data", "fonts", "ttf",
)
if not os.path.isdir(FONT_DIR):
    FONT_DIR = r"C:\Windows\Fonts"


def register_fonts():
    def add(name, filename):
        path = os.path.join(FONT_DIR, filename)
        if os.path.exists(path):
            pdfmetrics.registerFont(TTFont(name, path))
            return True
        return False

    candidates = {
        "Body": ["DejaVuSans.ttf", "segoeui.ttf", "arial.ttf"],
        "Body-Bold": ["DejaVuSans-Bold.ttf", "segoeuib.ttf", "arialbd.ttf"],
        "Body-Italic": ["DejaVuSans-Oblique.ttf", "segoeuii.ttf", "ariali.ttf"],
        "Mono": ["DejaVuSansMono.ttf", "consola.ttf", "cour.ttf"],
        "Mono-Bold": ["DejaVuSansMono-Bold.ttf", "consolab.ttf", "courbd.ttf"],
    }
    chosen = {}
    for role, names in candidates.items():
        for n in names:
            if add(role, n):
                chosen[role] = role
                break
        else:
            chosen[role] = "Helvetica" if "Mono" not in role else "Courier"
    return chosen


def build_styles(F):
    ss = getSampleStyleSheet()
    base = dict(fontName=F["Body"], textColor=DARK, leading=15, fontSize=9.5)
    styles = {
        "title": ParagraphStyle("title", parent=ss["Title"], fontName=F["Body-Bold"],
                                fontSize=26, leading=32, textColor=DARK, spaceAfter=6),
        "subtitle": ParagraphStyle("subtitle", parent=ss["Normal"], fontName=F["Body"],
                                   fontSize=12, leading=18, textColor=GREY, alignment=TA_CENTER),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName=F["Body-Bold"],
                             fontSize=16, leading=21, textColor=ACCENT,
                             spaceBefore=16, spaceAfter=8, keepWithNext=True),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName=F["Body-Bold"],
                             fontSize=12.5, leading=17, textColor=DARK,
                             spaceBefore=12, spaceAfter=5, keepWithNext=True),
        "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontName=F["Body-Bold"],
                             fontSize=10.5, leading=14, textColor=ACCENT,
                             spaceBefore=10, spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("body", parent=ss["BodyText"], **base,
                               alignment=TA_JUSTIFY, spaceAfter=6),
        "bullet": ParagraphStyle("bullet", parent=ss["BodyText"], **base,
                                 leftIndent=13, bulletIndent=3, spaceAfter=3),
        "number": ParagraphStyle("number", parent=ss["BodyText"], **base,
                                 leftIndent=18, bulletIndent=3, spaceAfter=3),
        "quote": ParagraphStyle("quote", parent=ss["BodyText"],
                                fontName=F["Body"], fontSize=9.5, leading=15,
                                leftIndent=12, textColor=GREY, spaceAfter=6),
        "cell": ParagraphStyle("cell", parent=ss["BodyText"], fontName=F["Body"],
                               fontSize=8.2, leading=10.5, textColor=DARK),
        "cellb": ParagraphStyle("cellb", parent=ss["BodyText"], fontName=F["Body-Bold"],
                                fontSize=8.2, leading=10.5, textColor=colors.white),
        "code": ParagraphStyle("code", parent=ss["Code"], fontName=F["Mono"],
                               fontSize=7.8, leading=9.8, textColor=DARK,
                               backColor=colors.HexColor("#F3F5F6"),
                               borderPadding=5, leftIndent=4, spaceAfter=7),
    }
    return styles


INLINE_RE = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))")


def inline(text, F):
    """Convert Markdown inline markup to ReportLab XML fragments."""
    out = []
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            code = html.escape(part[1:-1])
            out.append('<font face="%s" size="8.6" color="#0F6E6C">%s</font>'
                       % (F["Mono"], code))
        elif part.startswith("**") and part.endswith("**"):
            out.append("<b>%s</b>" % html.escape(part[2:-2]))
        elif part.startswith("*") and part.endswith("*") and len(part) > 1:
            out.append("<i>%s</i>" % html.escape(part[1:-1]))
        elif part.startswith("["):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part)
            if m:
                out.append('<link href="%s" color="#0F6E6C"><u>%s</u></link>'
                           % (html.escape(m.group(2)), html.escape(m.group(1))))
            else:
                out.append(html.escape(part))
        else:
            out.append(html.escape(part))
    return "".join(out)


def parse_table(lines, i, styles, F):
    header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
    i += 1
    if i < len(lines) and re.match(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$", lines[i]):
        i += 1
    rows = []
    align = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        rows.append([inline(c, F) for c in cells])
        i += 1
    data = [[Paragraph(inline(c, F), styles["cellb"]) for c in header]]
    data += [[Paragraph(c, styles["cell"]) for c in r] for r in rows]
    tbl = Table(data, repeatRows=1, hAlign="LEFT", colWidths=None)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C8D4D6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ACCENT_LIGHT]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    tbl.setStyle(TableStyle(style))
    return tbl, i


def convert(md_path, pdf_path, F, styles):
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.read().replace("\r\n", "\n").split("\n")

    # Use the document's first H1 as the running header / PDF title.
    doc_title = "Project Documentation"
    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    doc = BaseDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=20 * mm, rightMargin=18 * mm,
        topMargin=20 * mm, bottomMargin=18 * mm,
        title=doc_title, author="OS_ONE_NEW_OS",
        subject="Project documentation",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont(F["Body"], 7.5)
        canvas.setFillColor(GREY)
        canvas.drawString(doc.leftMargin, A4[1] - 12 * mm,
                          "%s  |  OS_ONE_NEW_OS" % doc_title)
        canvas.setStrokeColor(colors.HexColor("#C8D4D6"))
        canvas.line(doc.leftMargin, A4[1] - 14 * mm,
                    A4[0] - doc.rightMargin, A4[1] - 14 * mm)
        canvas.line(doc.leftMargin, 14 * mm, A4[0] - doc.rightMargin, 14 * mm)
        canvas.drawString(doc.leftMargin, 10 * mm, "Generated from %s" % os.path.basename(md_path))
        canvas.drawRightString(A4[0] - doc.rightMargin, 10 * mm, "Page %d" % doc.page)
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=decorate)])

    story = []
    i = 0
    paragraph_buf = []

    def flush():
        if paragraph_buf:
            text = " ".join(s.strip() for s in paragraph_buf if s.strip())
            paragraph_buf.clear()
            if text:
                story.append(Paragraph(inline(text, F), styles["body"]))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush(); i += 1; continue

        if stripped.startswith("```"):
            flush()
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].replace("\t", "    "))
                i += 1
            i += 1
            safe = [html.escape(c) for c in code_lines]
            story.append(Preformatted("\n".join(safe), styles["code"]))
            continue

        if stripped.startswith("|---") or re.match(r"^\|[\s:|-]+\|$", stripped):
            flush()
            tbl, i = parse_table(lines, i, styles, F)
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 7))
            continue

        if stripped.startswith("|"):
            flush()
            tbl, i = parse_table(lines, i, styles, F)
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 7))
            continue

        if re.match(r"^#{1,6}\s", stripped):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped.lstrip("#").strip()
            key = {1: "h1", 2: "h2"}.get(level, "h3")
            if level == 1:
                story.append(Spacer(1, 2))
            story.append(Paragraph(inline(text, F), styles[key]))
            i += 1
            continue

        if stripped in ("---", "***", "___"):
            flush()
            story.append(Spacer(1, 2))
            hr = Table([[""]], colWidths=[doc.width], rowHeights=[1])
            hr.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.6, ACCENT)]))
            story.append(hr)
            story.append(Spacer(1, 4))
            i += 1
            continue

        if stripped.startswith(">"):
            flush()
            text = stripped.lstrip(">").strip()
            story.append(Paragraph(inline(text, F), styles["quote"]))
            i += 1
            continue

        m = re.match(r"^[-*]\s+(.*)$", stripped)
        if m:
            flush()
            story.append(Paragraph(inline(m.group(1), F), styles["bullet"],
                                   bulletText="\u2022"))
            i += 1
            continue

        m = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m:
            flush()
            n = int(re.match(r"^(\d+)", stripped).group(1))
            story.append(Paragraph(inline(m.group(1), F), styles["number"],
                                   bulletText="%d." % n))
            i += 1
            continue

        paragraph_buf.append(stripped)
        i += 1

    flush()
    doc.build(story)
    print("Wrote %s" % pdf_path)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    F = register_fonts()
    styles = build_styles(F)
    convert(sys.argv[1], sys.argv[2], F, styles)


if __name__ == "__main__":
    main()
