from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
THESIS_DIR = ROOT / "thesis"
DOCX_PATH = THESIS_DIR / "msc_thesis_body_ready.docx"

IMAGES = {
    "architecture": ROOT / "System_Architecture_Diagram.png",
    "training": ROOT / "training_history.png",
    "confusion": ROOT / "confusion_matrix.png",
    "login": ROOT / "Screenshot" / "Screenshot_20260410-093712.Chrome.png",
    "register": ROOT / "Screenshot" / "Screenshot_20260410-093707.Chrome.png",
    "success": ROOT / "Screenshot" / "Screenshot_20260410-093336.Chrome.png",
    "failure": ROOT / "Screenshot" / "Screenshot_20260404-102145.Chrome.png",
}


def insert_paragraph_after(paragraph: Paragraph, text: str = "") -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if text:
        new_para.add_run(text)
    return new_para


def remove_paragraph(paragraph: Paragraph) -> None:
    element = paragraph._element
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def clear_paragraph(paragraph: Paragraph) -> None:
    p = paragraph._element
    for child in list(p):
        p.remove(child)


def style_caption(paragraph: Paragraph, text: str) -> None:
    clear_paragraph(paragraph)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(10)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    run.italic = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)


def style_image_paragraph(paragraph: Paragraph, image_path: Path, width_inches: float) -> None:
    clear_paragraph(paragraph)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))


def set_plain_text(paragraph: Paragraph, text: str) -> None:
    clear_paragraph(paragraph)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def paragraphs_by_text(doc: Document) -> dict[str, Paragraph]:
    mapping: dict[str, Paragraph] = {}
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt and txt not in mapping:
            mapping[txt] = p
    return mapping


def replace_placeholder_with_figure(doc: Document, placeholder_text: str, image_key: str, caption_text: str, width: float) -> None:
    lookup = paragraphs_by_text(doc)
    para = lookup.get(placeholder_text)
    if not para:
        return
    style_image_paragraph(para, IMAGES[image_key], width)
    cap = insert_paragraph_after(para)
    style_caption(cap, caption_text)


def rebuild_figure_list(doc: Document) -> None:
    paragraphs = doc.paragraphs
    start = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "List of Figures")
    end = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "List of Abbreviations")

    for idx in range(end - 1, start, -1):
        if paragraphs[idx].text.strip():
            remove_paragraph(paragraphs[idx])

    insert_after = doc.paragraphs[start]
    figure_lines = [
        "Figure 4.1 Overall system architecture of LiveAuth",
        "Figure 5.1 Confusion matrix of the final validation run",
        "Figure 5.2 Training and validation history of the liveness model",
        "Figure 5.3 Login interface of the developed web application",
        "Figure 5.4 Registration interface of the developed web application",
        "Figure 5.5 Successful authentication screen of the developed web application",
        "Figure 5.6 Failed verification screen of the developed web application",
    ]
    current = insert_after
    for line in figure_lines:
        current = insert_paragraph_after(current)
        set_plain_text(current, line)


def ensure_figure_list_entries(doc: Document) -> None:
    required = [
        "Figure 4.1 Overall system architecture of LiveAuth",
        "Figure 5.1 Confusion matrix of the final validation run",
        "Figure 5.2 Training and validation history of the liveness model",
        "Figure 5.3 Login interface of the developed web application",
        "Figure 5.4 Registration interface of the developed web application",
        "Figure 5.5 Successful authentication screen of the developed web application",
        "Figure 5.6 Failed verification screen of the developed web application",
    ]
    current_texts = [p.text.strip() for p in doc.paragraphs]
    if all(line in current_texts for line in required):
        return

    start = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "List of Figures")
    end = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "List of Abbreviations")
    for idx in range(end - 1, start, -1):
        if doc.paragraphs[idx].text.strip():
            remove_paragraph(doc.paragraphs[idx])

    current = doc.paragraphs[start]
    for line in required:
        current = insert_paragraph_after(current)
        set_plain_text(current, line)


def remove_duplicate_caption_text(doc: Document) -> None:
    duplicates = {
        "Figure 5.1 Training and validation history of the liveness model",
        "Suggested caption: Training and validation loss curves with automatic learning-rate reduction and early stopping.",
        "Figure 5.2 Confusion matrix of the final validation run",
        "Suggested caption: Confusion matrix showing strong spoof rejection and acceptable genuine-user recognition on the validation dataset.",
        "Figure 5.3 Login interface of the developed web application",
        "Suggested caption: Login interface showing the two-stage authentication flow with credential verification followed by face scan.",
        "Figure 5.4 Registration interface of the developed web application",
        "Suggested caption: Registration interface used to capture multiple facial enrollment images.",
    }
    for idx, p in enumerate(list(doc.paragraphs), start=1):
        if idx > 200 and p.text.strip() in duplicates:
            remove_paragraph(p)


def add_success_and_failure_figures(doc: Document) -> None:
    lookup = paragraphs_by_text(doc)
    anchor = lookup.get(
        "The system includes a registration page, a login page, and a post-authentication home screen. "
        "The registration page collects personal details and captures multiple enrollment images. "
        "The login page validates credentials and initiates live face verification. "
        "The home page confirms successful authentication. The interface was refined to support mobile access through secure HTTPS tunneling and compressed frame transmission."
    )
    if not anchor:
        return

    img1 = insert_paragraph_after(anchor)
    style_image_paragraph(img1, IMAGES["success"], 2.45)
    cap1 = insert_paragraph_after(img1)
    style_caption(cap1, "Figure 5.5: Successful authentication screen of the developed web application.")

    img2 = insert_paragraph_after(cap1)
    style_image_paragraph(img2, IMAGES["failure"], 2.45)
    cap2 = insert_paragraph_after(img2)
    style_caption(cap2, "Figure 5.6: Failed verification screen of the developed web application.")


def main() -> None:
    doc = Document(str(DOCX_PATH))

    rebuild_figure_list(doc)

    replace_placeholder_with_figure(
        doc,
        "[Insert Figure 4.1 here: Overall system architecture of LiveAuth]",
        "architecture",
        "Figure 4.1: Overall system architecture of LiveAuth.",
        6.0,
    )
    replace_placeholder_with_figure(
        doc,
        "[Insert Figure 5.2 here: Confusion matrix of the final validation run]",
        "confusion",
        "Figure 5.1: Confusion matrix of the final validation run.",
        5.6,
    )
    replace_placeholder_with_figure(
        doc,
        "[Insert Figure 5.1 here: Training and validation history of the liveness model]",
        "training",
        "Figure 5.2: Training and validation history of the liveness model.",
        5.8,
    )
    replace_placeholder_with_figure(
        doc,
        "[Insert Figure 5.3 here: Login interface screenshot]",
        "login",
        "Figure 5.3: Login interface of the developed web application.",
        2.45,
    )
    replace_placeholder_with_figure(
        doc,
        "[Insert Figure 5.4 here: Registration interface screenshot]",
        "register",
        "Figure 5.4: Registration interface of the developed web application.",
        2.45,
    )

    add_success_and_failure_figures(doc)
    remove_duplicate_caption_text(doc)
    ensure_figure_list_entries(doc)

    doc.save(str(DOCX_PATH))
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
