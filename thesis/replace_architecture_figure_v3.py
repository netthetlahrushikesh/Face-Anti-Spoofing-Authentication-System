from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
DOCX_PATH = ROOT / "thesis" / "msc_thesis_body_ready_v3.docx"
IMG_PATH = ROOT / "System_Architecture_Diagram_v2_word.png"


def clear_paragraph(paragraph) -> None:
    p = paragraph._element
    for child in list(p):
        p.remove(child)


def has_drawing(paragraph) -> bool:
    return bool(paragraph._p.xpath(".//w:drawing"))


def replace_figure_4_1(doc: Document) -> bool:
    paragraphs = doc.paragraphs
    caption_indices = []
    for i, paragraph in enumerate(paragraphs):
        text = paragraph.text.strip().lower()
        if text.startswith("figure 4.1"):
            caption_indices.append(i)

    if not caption_indices:
        return False

    image_idx = None
    for caption_idx in caption_indices:
        for i in range(caption_idx - 1, max(-1, caption_idx - 10), -1):
            if has_drawing(paragraphs[i]):
                image_idx = i
                break
        if image_idx is not None:
            break

    if image_idx is None:
        return False

    figure_para = paragraphs[image_idx]
    clear_paragraph(figure_para)
    figure_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure_para.paragraph_format.space_before = Pt(6)
    figure_para.paragraph_format.space_after = Pt(2)

    run = figure_para.add_run()
    run.add_picture(str(IMG_PATH), width=Inches(6.35))
    return True


def main() -> None:
    if not DOCX_PATH.exists():
        raise FileNotFoundError(f"Missing docx: {DOCX_PATH}")
    if not IMG_PATH.exists():
        raise FileNotFoundError(f"Missing image: {IMG_PATH}")

    doc = Document(str(DOCX_PATH))
    replaced = replace_figure_4_1(doc)
    if not replaced:
        raise RuntimeError("Could not locate Figure 4.1 caption or image paragraph in v3 document")

    doc.save(str(DOCX_PATH))
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
