from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "msc_thesis_master_draft.md"
OUTPUT = ROOT / "msc_thesis_body_ready.docx"

FRONT_MATTER_SECTIONS = {
    "Title Page",
    "Submission Page",
    "Declaration and Approval",
    "Acknowledgements",
    "Abstract",
    "Table of Contents",
    "List of Tables",
    "List of Figures",
    "List of Abbreviations",
}


def clean_text(text: str) -> str:
    text = text.replace("**", "")
    text = text.replace("`", "")
    return text.strip()


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if bold else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(11)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")

    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"

    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")

    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_end)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1.25)
    section.right_margin = Inches(1)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)

    for section in doc.sections:
        footer = section.footer
        footer_p = footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_page_number(footer_p)


def add_paragraph(
    doc: Document,
    text: str,
    *,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    bold: bool = False,
    italic: bool = False,
    size: int = 12,
    first_line_indent: float | None = 0.5,
    space_before: int = 0,
    space_after: int = 8,
    line_spacing: float = 1.5,
) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if first_line_indent is not None:
        p.paragraph_format.first_line_indent = Inches(first_line_indent)
    else:
        p.paragraph_format.first_line_indent = Inches(0)
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)


def add_heading(doc: Document, text: str, level: int) -> None:
    if level == 1:
        add_paragraph(
            doc,
            text,
            align=WD_ALIGN_PARAGRAPH.CENTER,
            bold=True,
            size=14,
            first_line_indent=None,
            space_before=0,
            space_after=12,
            line_spacing=1.15,
        )
    elif level == 2:
        add_paragraph(
            doc,
            text,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            bold=True,
            size=12,
            first_line_indent=None,
            space_before=10,
            space_after=6,
            line_spacing=1.15,
        )
    else:
        add_paragraph(
            doc,
            text,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            bold=True,
            italic=True,
            size=12,
            first_line_indent=None,
            space_before=8,
            space_after=4,
            line_spacing=1.15,
        )


def add_list_item(doc: Document, text: str, numbered: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.2)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.5
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(12)


def add_markdown_table(doc: Document, rows: list[str]) -> None:
    parsed: list[list[str]] = []
    for row in rows:
        pieces = [clean_text(piece) for piece in row.strip().strip("|").split("|")]
        if all(set(piece) <= {"-", ":"} for piece in pieces):
            continue
        parsed.append(pieces)
    if not parsed:
        return

    table = doc.add_table(rows=len(parsed), cols=len(parsed[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for r_idx, row in enumerate(parsed):
        for c_idx, value in enumerate(row):
            set_cell_text(table.cell(r_idx, c_idx), value, bold=(r_idx == 0))

    doc.add_paragraph()


def add_placeholder(doc: Document, text: str) -> None:
    add_paragraph(
        doc,
        text,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        italic=True,
        size=11,
        first_line_indent=None,
        space_before=4,
        space_after=8,
        line_spacing=1.0,
    )


def parse_blocks(lines: list[str]) -> list[tuple[str, object]]:
    blocks: list[tuple[str, object]] = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\n")
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            blocks.append(("heading", (level, clean_text(stripped[level:]))))
            i += 1
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines = []
            while i < len(lines):
                probe = lines[i].strip()
                if probe.startswith("|") and probe.endswith("|"):
                    table_lines.append(probe)
                    i += 1
                else:
                    break
            blocks.append(("table", table_lines))
            continue

        if re.match(r"^-\s+", stripped):
            items = []
            while i < len(lines):
                probe = lines[i].strip()
                if re.match(r"^-\s+", probe):
                    items.append(re.sub(r"^-\s+", "", probe))
                    i += 1
                else:
                    break
            blocks.append(("bullet_list", items))
            continue

        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines):
                probe = lines[i].strip()
                if re.match(r"^\d+\.\s+", probe):
                    items.append(probe)
                    i += 1
                else:
                    break
            blocks.append(("number_list", items))
            continue

        paragraph_lines = [stripped]
        previous_hard_break = line.endswith("  ")
        i += 1
        while i < len(lines):
            if previous_hard_break:
                break
            probe = lines[i].strip()
            if (
                not probe
                or probe.startswith("#")
                or (probe.startswith("|") and probe.endswith("|"))
                or re.match(r"^-\s+", probe)
                or re.match(r"^\d+\.\s+", probe)
            ):
                break
            paragraph_lines.append(probe)
            previous_hard_break = lines[i].endswith("  ")
            i += 1
        blocks.append(("paragraph", " ".join(clean_text(x) for x in paragraph_lines)))

    return blocks


def build_doc() -> None:
    doc = Document()
    configure_document(doc)

    raw_lines = SOURCE.read_text(encoding="utf-8").splitlines()
    blocks = parse_blocks(raw_lines)

    current_front = None
    first_block = True

    for kind, data in blocks:
        if kind == "heading":
            level, text = data
            if text == "M.Sc. Thesis Master Draft":
                continue

            if level == 2 and text in FRONT_MATTER_SECTIONS:
                if not first_block:
                    doc.add_page_break()
                first_block = False
                current_front = text
                add_heading(doc, text, 1)
                continue

            if level == 1:
                doc.add_page_break()
                current_front = None
                add_heading(doc, text, 1)
                continue

            add_heading(doc, text, min(level, 3))
            if text == "4.1 Overall System Architecture":
                add_placeholder(doc, "[Insert Figure 4.1 here: Overall system architecture of LiveAuth]")
            elif text == "5.3 Validation Results of the Liveness Model":
                add_placeholder(doc, "[Insert Figure 5.2 here: Confusion matrix of the final validation run]")
            elif text == "5.4 Training Behavior":
                add_placeholder(doc, "[Insert Figure 5.1 here: Training and validation history of the liveness model]")
            elif text == "5.6 Interface Validation":
                add_placeholder(doc, "[Insert Figure 5.3 here: Login interface screenshot]")
                add_placeholder(doc, "[Insert Figure 5.4 here: Registration interface screenshot]")
            continue

        if kind == "table":
            add_markdown_table(doc, data)
            continue

        if kind == "bullet_list":
            for item in data:
                add_list_item(doc, f"- {clean_text(item)}")
            continue

        if kind == "number_list":
            for item in data:
                add_list_item(doc, clean_text(item), numbered=True)
            continue

        if kind == "paragraph":
            text = clean_text(data)
            if current_front in {"Title Page", "Submission Page"}:
                add_paragraph(
                    doc,
                    text,
                    align=WD_ALIGN_PARAGRAPH.CENTER,
                    bold=False,
                    size=12,
                    first_line_indent=None,
                    space_before=0,
                    space_after=6,
                    line_spacing=1.15,
                )
            elif current_front in {"Table of Contents", "List of Tables", "List of Figures"}:
                add_paragraph(
                    doc,
                    text,
                    align=WD_ALIGN_PARAGRAPH.LEFT,
                    bold=False,
                    size=12,
                    first_line_indent=None,
                    space_before=0,
                    space_after=4,
                    line_spacing=1.15,
                )
            else:
                add_paragraph(doc, text)

    doc.save(OUTPUT)


if __name__ == "__main__":
    build_doc()
    print(OUTPUT)
