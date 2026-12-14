"""Build the editable Word manuscript with the supplied IEEE Access-style layout."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, Pt, RGBColor

from . import content as C
from .assembly import assemble
from .exhibits import FIG, FIGURES, PANELS, TABLES


# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------
def set_cell_background(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.makeelement(qn("w:shd"), {
        qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): hex_color})
    tcPr.append(shd)


class PaperBuilder:
    def __init__(self):
        self.doc = Document()
        self._base_styles()
        self.doc.core_properties.title = C.TITLE
        self.doc.core_properties.author = C.AUTHORS
        self.doc.core_properties.subject = "Wildlife Watch Zone technical manuscript"

    def _base_styles(self):
        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(10)
        normal.paragraph_format.line_spacing = 1.0
        normal.paragraph_format.space_after = Pt(3)
        for section in self.doc.sections:
            section.top_margin = Inches(0.75)
            section.bottom_margin = Inches(0.75)
            section.left_margin = Inches(0.75)
            section.right_margin = Inches(0.75)

    # -- front matter is single column; body is two columns
    def add_title_block(self, title, authors, affil):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(title)
        r.bold = True
        r.font.size = Pt(20)
        r.font.name = "Times New Roman"

        for text, size, italic in ((authors, 11, False), (affil, 9, True)):
            if text:
                p = self.doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(text)
                r.font.size = Pt(size)
                r.italic = italic

    def add_abstract(self, abstract, index_terms):
        p = self.doc.add_paragraph()
        r = p.add_run("ABSTRACT  ")
        r.bold = True
        r.font.size = Pt(9)
        r2 = p.add_run(abstract)
        r2.font.size = Pt(9)
        r2.bold = True  # IEEE Access abstracts are bold

        p = self.doc.add_paragraph()
        r = p.add_run("INDEX TERMS  ")
        r.bold = True
        r.font.size = Pt(9)
        r2 = p.add_run(index_terms)
        r2.font.size = Pt(9)

    def start_two_columns(self):
        new = self.doc.add_section(WD_SECTION.CONTINUOUS)
        cols = new._sectPr.xpath("./w:cols")[0]
        cols.set(qn("w:num"), "2")
        cols.set(qn("w:space"), "360")
        new.top_margin = Inches(0.7)
        new.bottom_margin = Inches(0.7)
        new.left_margin = Inches(0.6)
        new.right_margin = Inches(0.6)

    def heading(self, text, level=1):
        p = self.doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(7 if level == 1 else 3)
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(11 if level == 1 else 10)
        r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        return p

    def body(self, text, justify=True):
        p = self.doc.add_paragraph()
        if justify:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run(text)
        r.font.size = Pt(10)
        r.font.name = "Times New Roman"
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.first_line_indent = Inches(0.18)
        return p

    def algorithm(self, steps):
        for index, step in enumerate(steps):
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.keep_with_next = index < len(steps) - 1
            r = p.add_run(step)
            r.font.size = Pt(8)
            r.font.name = "Consolas"

    def figure(self, number):
        filename, caption = FIGURES[number]
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(FIG / filename), width=Inches(3.3))
        self.caption(caption, above=number == 3)
        if number == 3:
            for index, panel in enumerate(PANELS):
                credit = self.doc.add_paragraph()
                credit.paragraph_format.keep_with_next = index < len(PANELS) - 1
                credit.paragraph_format.space_after = Pt(1)
                credit.add_run(f"({panel['panel']}) ").font.size = Pt(8)
                self.add_link(credit, panel["source"], panel["credit"])
                credit.add_run(". ").font.size = Pt(8)
                if panel["license_url"]:
                    self.add_link(credit, panel["license_url"], panel["license"])
                    credit.add_run(".").font.size = Pt(8)
                else:
                    credit.add_run(panel["license"] + ".").font.size = Pt(8)

    def caption(self, text, above=False):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = above
        r = p.add_run(text)
        r.font.size = Pt(8)
        r.bold = True

    def table(self, number):
        caption, header, rows, fractions = TABLES[number]
        self.caption(caption, above=True)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.autofit = False
        for column, width in zip(t.columns, fractions):
            column.width = Inches(3.45 * width)
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for index, values in enumerate([header, *rows]):
            row = t.rows[0] if index == 0 else t.add_row()
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell, value, width in zip(row.cells, values, fractions):
                cell.width = Inches(3.45 * width)
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.keep_with_next = index < len(rows)
                run = p.add_run(str(value))
                run.font.size = Pt(8)
                if index == 0:
                    run.bold = True
                    set_cell_background(cell, "1F4E79")
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                elif index == len(rows):
                    run.bold = True
                    set_cell_background(cell, "E8F0FE")

    def reference(self, number, citation, url, locator):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Inches(0.18)
        p.paragraph_format.first_line_indent = Inches(-0.18)
        number_run = p.add_run(f"[{number}] ")
        number_run.bold = True
        number_run.font.size = Pt(8)
        p.add_run(citation + " ").font.size = Pt(8)
        self.add_link(p, url, locator)

    @staticmethod
    def add_link(paragraph, url, text):
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
        run = paragraph.add_run(text)
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        link.append(run._r)
        paragraph._p.append(link)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "Wildlife_Watch_Zone_IEEE_Access.docx"
    builder = PaperBuilder()
    builder.add_title_block(C.TITLE, C.AUTHORS, C.AFFIL)
    builder.add_abstract(C.ABSTRACT, C.INDEX_TERMS)
    builder.start_two_columns()
    assemble(builder)
    builder.doc.save(output)
    print(output.resolve())


if __name__ == "__main__":
    main()
