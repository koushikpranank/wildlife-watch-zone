"""Build the PDF with the supplied two-column IEEE Access-style layout."""
from __future__ import annotations

from argparse import ArgumentParser
from html import escape
from pathlib import Path

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image,
                                KeepTogether, NextPageTemplate, PageTemplate,
                                Paragraph, Table, TableStyle)

from . import content as C
from .assembly import assemble
from .exhibits import FIG, FIGURES, PANELS, TABLES

NAVY = colors.HexColor("#1F4E79")
LIGHTBLUE = colors.HexColor("#E8F0FE")


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
def make_styles():
    ss = getSampleStyleSheet()
    styles = {}
    styles["title"] = ParagraphStyle(
        "title", parent=ss["Title"], fontName="Times-Bold", fontSize=17,
        leading=20, alignment=TA_CENTER, spaceAfter=8)
    styles["authors"] = ParagraphStyle(
        "authors", fontName="Times-Roman", fontSize=11, alignment=TA_CENTER,
        spaceAfter=4)
    styles["affil"] = ParagraphStyle(
        "affil", fontName="Times-Italic", fontSize=8.5, alignment=TA_CENTER,
        spaceAfter=8)
    styles["abstract"] = ParagraphStyle(
        "abstract", fontName="Times-Bold", fontSize=8.5, leading=10.5,
        alignment=TA_JUSTIFY, spaceAfter=6)
    styles["idxterms"] = ParagraphStyle(
        "idxterms", fontName="Times-Roman", fontSize=8.5, leading=10.5,
        alignment=TA_JUSTIFY, spaceAfter=6)
    styles["h1"] = ParagraphStyle(
        "h1", fontName="Times-Bold", fontSize=10.5, leading=13, textColor=NAVY,
        spaceBefore=8, spaceAfter=3, keepWithNext=True)
    styles["h2"] = ParagraphStyle(
        "h2", fontName="Times-Bold", fontSize=9.5, leading=12, textColor=NAVY,
        spaceBefore=4, spaceAfter=2, keepWithNext=True)
    styles["body"] = ParagraphStyle(
        "body", fontName="Times-Roman", fontSize=9.3, leading=11.6,
        alignment=TA_JUSTIFY, spaceAfter=3, firstLineIndent=10)
    styles["mono"] = ParagraphStyle(
        "mono", fontName="Courier", fontSize=7.6, leading=9.5, spaceAfter=0.5)
    styles["caption"] = ParagraphStyle(
        "caption", fontName="Times-Bold", fontSize=7.6, leading=9.2,
        alignment=TA_CENTER, spaceBefore=2, spaceAfter=6)
    styles["ref"] = ParagraphStyle(
        "ref", fontName="Times-Roman", fontSize=7.8, leading=9.6,
        alignment=TA_JUSTIFY, spaceAfter=2, leftIndent=12, firstLineIndent=-12)
    styles["credit"] = ParagraphStyle(
        "credit", fontName="Times-Roman", fontSize=7.4, leading=9.1,
        spaceAfter=1)
    return styles


# ---------------------------------------------------------------------------
# Layout: page 1 has a full-width banner then two columns; later pages 2-col
# ---------------------------------------------------------------------------
def build_doc(output):
    doc = BaseDocTemplate(
        str(output), pagesize=letter,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch)

    fw = doc.width
    gap = 0.25 * inch
    col_w = (fw - gap) / 2
    banner_h = 2.7 * inch

    # Page 1: banner frame (full width) + two columns below.
    banner = Frame(doc.leftMargin, doc.bottomMargin + doc.height - banner_h,
                   fw, banner_h, id="banner", showBoundary=0)
    p1_left = Frame(doc.leftMargin, doc.bottomMargin, col_w,
                    doc.height - banner_h - 0.1 * inch, id="p1l")
    p1_right = Frame(doc.leftMargin + col_w + gap, doc.bottomMargin, col_w,
                     doc.height - banner_h - 0.1 * inch, id="p1r")

    # Later pages: two equal columns.
    left = Frame(doc.leftMargin, doc.bottomMargin, col_w, doc.height, id="l")
    right = Frame(doc.leftMargin + col_w + gap, doc.bottomMargin, col_w,
                  doc.height, id="r")

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Times-Roman", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawCentredString(letter[0] / 2, 0.35 * inch,
                                 f"Wildlife Watch Zone - Page {d.page}")
        canvas.restoreState()

    doc.title = C.TITLE
    doc.author = C.AUTHORS
    doc.subject = "Wildlife Watch Zone technical manuscript"
    doc.addPageTemplates([
        PageTemplate(id="first", frames=[banner, p1_left, p1_right],
                     onPage=footer),
        PageTemplate(id="two", frames=[left, right], onPage=footer),
    ])
    return doc, col_w


class PaperBuilder:
    def __init__(self, output):
        self.styles = make_styles()
        self.document, col_width = build_doc(output)
        self.width = col_width - 12
        self.story = []
        self.add(C.TITLE, "title")
        if C.AUTHORS:
            self.add(C.AUTHORS, "authors")
        if C.AFFIL:
            self.add(C.AFFIL, "affil")
        self.add("ABSTRACT  " + C.ABSTRACT, "abstract")
        self.story.append(Paragraph(
            "<b>INDEX TERMS</b>&nbsp;&nbsp;" + escape(C.INDEX_TERMS),
            self.styles["idxterms"],
        ))
        self.story.extend([NextPageTemplate("two"), FrameBreak()])

    def add(self, text, style):
        self.story.append(Paragraph(escape(text), self.styles[style]))

    def heading(self, text, level=1):
        self.add(text, f"h{level}")

    def body(self, text):
        self.add(text, "body")

    def algorithm(self, steps):
        lines = [Paragraph(escape(step).replace("   ", "&nbsp;&nbsp;&nbsp;"),
                           self.styles["mono"]) for step in steps]
        self.story.append(KeepTogether(lines))

    def figure(self, number):
        filename, caption = FIGURES[number]
        path = FIG / filename
        with PILImage.open(path) as source:
            width, height = source.size
        flow = Image(str(path), width=self.width, height=self.width * height / width)
        items = [flow, Paragraph(escape(caption), self.styles["caption"])]
        if number == 3:
            for panel in PANELS:
                source = link(panel["source"], panel["credit"])
                license_text = escape(panel["license"])
                if panel["license_url"]:
                    license_text = link(panel["license_url"], panel["license"])
                items.append(Paragraph(
                    f"({panel['panel']}) {source}. {license_text}.", self.styles["credit"]
                ))
        self.story.append(KeepTogether(items))

    def table(self, number):
        caption, header, rows, fractions = TABLES[number]
        header_style = ParagraphStyle("header", fontName="Times-Bold", fontSize=7.2,
                                      leading=8.4, textColor=colors.white)
        cell_style = ParagraphStyle("cell", fontName="Times-Roman", fontSize=7.2,
                                    leading=8.4)
        highlight = ParagraphStyle("last", parent=cell_style, fontName="Times-Bold")
        data = [[Paragraph(escape(item), header_style) for item in header]]
        for index, row in enumerate(rows):
            style = highlight if index == len(rows) - 1 else cell_style
            data.append([Paragraph(escape(str(item)), style) for item in row])
        table = Table(data, colWidths=[self.width * value for value in fractions],
                      repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("BACKGROUND", (0, -1), (-1, -1), LIGHTBLUE),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        exhibit = [Paragraph(escape(caption), self.styles["caption"]), table]
        if number == 1:
            exhibit.insert(0, self.story.pop())
        self.story.append(KeepTogether(exhibit))

    def reference(self, number, citation, url, locator):
        self.story.append(Paragraph(
            f"[{number}] {escape(citation)} {link(url, locator)}", self.styles["ref"]
        ))


def link(url, text):
    return f'<link href="{escape(url, quote=True)}" color="#1F4E79">{escape(text)}</link>'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "Wildlife_Watch_Zone_IEEE_Access.pdf"
    builder = PaperBuilder(output)
    assemble(builder)
    builder.document.build(builder.story)
    print(output.resolve())


if __name__ == "__main__":
    main()
