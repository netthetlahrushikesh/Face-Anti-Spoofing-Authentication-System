from __future__ import annotations

from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.table import WD_ROW_HEIGHT_RULE, WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph
from docx.table import Table


ROOT = Path(__file__).resolve().parent.parent
THESIS_DIR = ROOT / "thesis"
DOCX_PATH = THESIS_DIR / "msc_thesis_body_ready.docx"
TRAINING_IMG = ROOT / "training_history.png"
SPLIT_DIR = THESIS_DIR / "generated"


def insert_paragraph_after(paragraph: Paragraph, text: str = "") -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if text:
        new_para.add_run(text)
    return new_para


def insert_table_after(paragraph: Paragraph, rows: int, cols: int) -> Table:
    parent = paragraph._parent
    table = parent.add_table(rows, cols, Inches(6.5))
    tbl, p = table._tbl, paragraph._p
    p.addnext(tbl)
    return table


def remove_paragraph(paragraph: Paragraph) -> None:
    parent = paragraph._element.getparent()
    if parent is not None:
        parent.remove(paragraph._element)


def clear_paragraph(paragraph: Paragraph) -> None:
    p = paragraph._element
    for child in list(p):
        p.remove(child)


def style_paragraph(
    paragraph: Paragraph,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    size: int = 12,
    color: str | None = None,
    space_before: int = 0,
    space_after: int = 6,
    first_line_indent: float | None = 0.5,
) -> None:
    clear_paragraph(paragraph)
    paragraph.alignment = align
    paragraph.paragraph_format.space_before = Pt(space_before)
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.3 if align == WD_ALIGN_PARAGRAPH.CENTER else 1.5
    if first_line_indent is None:
        paragraph.paragraph_format.first_line_indent = Inches(0)
    else:
        paragraph.paragraph_format.first_line_indent = Inches(first_line_indent)
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text: str, *, bold: bool = False, fill: str | None = None, color: str | None = None, center: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(10.5)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if fill:
        shade_cell(cell, fill)


def format_table(table: Table, widths: list[float] | None = None) -> None:
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                if idx < len(row.cells):
                    row.cells[idx].width = Inches(width)
    for row in table.rows:
        row.height_rule = WD_ROW_HEIGHT_RULE.AUTO


def paragraphs_by_text(doc: Document) -> dict[str, list[Paragraph]]:
    mapping: dict[str, list[Paragraph]] = {}
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            mapping.setdefault(txt, []).append(p)
    return mapping


def create_training_splits() -> dict[str, Path]:
    SPLIT_DIR.mkdir(exist_ok=True)
    img = Image.open(TRAINING_IMG)
    w, h = img.size
    crops = {
        "loss": (0, 0, w // 3, h),
        "accuracy": (w // 3, 0, 2 * w // 3, h),
        "lr": (2 * w // 3, 0, w, h),
    }
    out = {}
    for key, box in crops.items():
        crop = img.crop(box)
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
        p = SPLIT_DIR / f"training_{key}_large.png"
        crop.save(p)
        out[key] = p
    return out


def add_table_block_after(anchor: Paragraph, title: str, headers: list[str], rows: list[list[str]], *, fills: tuple[str, str] = ("DCEBFA", "F6F9FC")) -> Paragraph:
    title_p = insert_paragraph_after(anchor)
    style_paragraph(title_p, title, bold=True, italic=False, align=WD_ALIGN_PARAGRAPH.LEFT, size=11, first_line_indent=None, space_before=6, space_after=4)
    table = insert_table_after(title_p, len(rows) + 1, len(headers))
    format_table(table, widths=[1.25, 2.15, 2.25, 1.2][:len(headers)])
    for idx, header in enumerate(headers):
        set_cell(table.cell(0, idx), header, bold=True, fill="1F4E79", color="FFFFFF", center=True)
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, value in enumerate(row):
            fill = fills[r_idx % 2]
            set_cell(table.cell(r_idx, c_idx), value, fill=fill)
    spacer = insert_paragraph_after(title_p)
    style_paragraph(spacer, "", first_line_indent=None, space_after=0)
    return spacer


def replace_workflow_section(doc: Document) -> None:
    lookup = paragraphs_by_text(doc)
    intro = lookup["The proposed workflow is shown conceptually in Figure 1.1."][0]
    fig_line = lookup["Figure 1.1 Conceptual workflow of the proposed authentication system"][0]
    arrow_line = lookup["User Registration -> Live Face Enrollment -> Face Embedding Generation -> User Login -> Password Verification -> Multi-frame Face Capture -> Liveness Detection -> Identity Matching -> Session Creation"][0]

    style_paragraph(
        intro,
        "The proposed workflow is organized into two operational phases: registration and authentication. "
        "Table 3.1 summarizes the end-to-end workflow in a clearer implementation-oriented form.",
        first_line_indent=0.5,
    )
    remove_paragraph(fig_line)
    remove_paragraph(arrow_line)

    step_anchor = intro
    step_anchor = add_table_block_after(
        step_anchor,
        "Table 3.1 Registration workflow of the proposed system",
        ["Step", "Input / Trigger", "Backend or Model Action", "Output"],
        [
            ["1", "User enters name, username, and password", "Frontend validates required fields and submits registration form", "Candidate user payload created"],
            ["2", "Five live face captures", "Browser compresses images before upload to reduce mobile payload size", "Enrollment frames sent to FastAPI backend"],
            ["3", "Uploaded frames", "Backend checks minimum live-face requirement using ResNet-18 liveness model", "Only valid live samples are retained"],
            ["4", "Validated samples", "User record is created in SQLite with hashed password", "Account stored securely"],
            ["5", "Stored enrollment images", "OpenFace generates facial embeddings and refreshes the inference engine", "User becomes ready for login"],
        ],
    )

    add_table_block_after(
        step_anchor,
        "Table 3.2 Authentication workflow of the proposed system",
        ["Step", "Input / Trigger", "Backend or Model Action", "Output"],
        [
            ["1", "Username and password", "FastAPI verifies hashed password against SQLite record", "Credential stage approved or rejected"],
            ["2", "Credential success", "Frontend opens face-scan stage and captures three browser frames", "Frame batch prepared for verification"],
            ["3", "Each frame", "Caffe SSD detects face and extracts face ROI", "Detected face region passed to inference"],
            ["4", "Detected face ROI", "TransferResNet predicts live or spoof with confidence", "Liveness result generated"],
            ["5", "Frames classified as live", "OpenFace compares claimant embedding with enrolled user embeddings", "Identity match score generated"],
            ["6", "Three frame results", "Majority decision logic accepts successful frames and creates a session", "Dashboard access granted or denied"],
        ],
    )


def replace_architecture_section(doc: Document) -> None:
    lookup = paragraphs_by_text(doc)
    placeholder = lookup["Figure 4.1: Overall system architecture of LiveAuth."][0]
    p210 = lookup["The overall architecture of LiveAuth consists of five major layers:"][0]
    p216 = lookup["Figure 4.1 Overall system architecture of LiveAuth"][0]
    p217 = lookup["Browser UI -> FastAPI Server -> Authentication Controller -> Inference Engine -> SQLite Database / Face Image Store / Embedding Store / Trained Model Assets"][0]

    style_paragraph(
        placeholder,
        "The current architecture of LiveAuth is better understood as a layered service pipeline instead of a single static image. "
        "Table 4.1 presents the updated architecture used in the final implementation.",
    )
    remove_paragraph(p210)
    remove_paragraph(p216)
    remove_paragraph(p217)

    add_table_block_after(
        placeholder,
        "Table 4.1 Updated layered system architecture of LiveAuth",
        ["Layer", "Current Components", "Main Responsibilities", "Technology"],
        [
            ["Presentation layer", "Login page, registration page, dashboard, service worker, manifest", "Collect credentials, capture camera frames, render user workflow", "HTML, CSS, JavaScript, PWA assets"],
            ["Application layer", "FastAPI routes for /, /login, /register_live, /verify_face, /home, /logout", "Validate requests, coordinate authentication stages, manage sessions", "FastAPI, Uvicorn, Jinja2"],
            ["Inference layer", "Face detector, liveness classifier, claimant-based identity verifier", "Detect faces, classify live/spoof, compare embeddings for claimed user", "OpenCV DNN, PyTorch, OpenFace"],
            ["Persistence layer", "SQLite user database, enrollment image folders, encoded face store", "Store hashed credentials, live enrollment images, reusable embeddings", "SQLite, local file storage, pickle"],
            ["Model asset layer", "Caffe SSD detector, ResNet-18 checkpoint, label encoder, OpenFace network", "Provide reusable runtime models and metadata-validated loading", "Caffe SSD, TransferResNet, OpenFace"],
        ],
    )

    reg_anchor = lookup["4.2 Registration Architecture"][0]
    reg_text = lookup["During registration, the frontend captures five facial images using the device camera. These images are compressed into manageable payload sizes before being transmitted to the server. The backend then performs preliminary liveness validation on each capture. Only images meeting minimum live-face requirements are retained for enrollment. The validated images are stored under a user-specific folder, and a face encoding script generates the embedding database entries required for later identity verification."][0]
    reg_fig = lookup["Figure 4.2 Registration workflow"][0]
    reg_arrow = lookup["User Input -> Browser Capture -> Payload Compression -> Backend Validation -> User Record Creation -> Image Storage -> Embedding Generation -> Engine Reload"][0]

    style_paragraph(
        reg_text,
        "Registration in the final system is a controlled enrollment pipeline in which only acceptable live samples are persisted. "
        "Table 4.2 presents the registration design in implementation order.",
    )
    remove_paragraph(reg_fig)
    remove_paragraph(reg_arrow)
    add_table_block_after(
        reg_text,
        "Table 4.2 Registration architecture and data flow",
        ["Stage", "Frontend Action", "Backend Action", "Stored Output"],
        [
            ["Account details", "User enters name, username, and password", "Backend validates required fields and password length", "Pending user payload"],
            ["Face capture", "Browser records five compressed frames", "Frames are decoded for liveness screening", "Temporary registration images"],
            ["Live enrollment filter", "User holds face in camera frame", "Backend keeps only frames satisfying minimum live-face conditions", "Validated live samples"],
            ["Credential storage", "Registration request is confirmed", "Password is hashed and saved in SQLite", "Persistent user record"],
            ["Embedding generation", "Enrollment completes", "OpenFace encodes face images and refreshes inference data", "Claimant embeddings ready for login"],
        ],
    )

    login_anchor = lookup["4.3 Login and Live Verification Architecture"][0]
    login_text = lookup["The login process is intentionally divided into two stages. First, credentials are validated against hashed passwords stored in SQLite. Once the credential stage succeeds, the user proceeds to the face scan stage. Each incoming frame is passed through:"][0]
    login_fig = lookup["Figure 4.3 Login and live verification workflow"][0]
    login_arrow = lookup["Credential Check -> Multi-frame Face Capture -> Face Detection -> Liveness Prediction -> Embedding Match -> Session Creation"][0]

    style_paragraph(
        login_text,
        "The login design separates credential verification from biometric verification. "
        "Table 4.3 and Table 4.4 show the runtime decision flow more clearly than the earlier arrow representation.",
    )
    # remove the short bullet list that follows the old intro
    for txt in ["- face detection,", "- face cropping,", "- liveness classification,", "- claimant-based identity verification."]:
        for p in paragraphs_by_text(doc).get(txt, []):
            remove_paragraph(p)
    remove_paragraph(login_fig)
    remove_paragraph(login_arrow)

    table_anchor = add_table_block_after(
        login_text,
        "Table 4.3 Login and live verification pipeline",
        ["Stage", "Runtime Operation", "Purpose", "Output"],
        [
            ["Credential gate", "Username and password checked against SQLite", "Reject invalid login before camera stage", "Pending authenticated claimant"],
            ["Frame capture", "Frontend captures three mobile/browser frames", "Collect multiple observations for robust decision making", "Frame batch"],
            ["Face detection", "Caffe SSD locates face ROI in each frame", "Ensure only facial content enters liveness and identity modules", "Face crop"],
            ["Liveness inference", "TransferResNet predicts real/spoof confidence", "Reject presentation attacks and unstable low-confidence frames", "Frame liveness score"],
            ["Claimant match", "OpenFace compares live embedding with claimed user embeddings", "Prevent cross-user nearest-neighbor mistakes", "Distance-based identity score"],
            ["Decision stage", "Majority logic accepts successful frames and creates session", "Improve stability across noisy mobile frames", "Dashboard access or denial"],
        ],
    )

    add_table_block_after(
        table_anchor,
        "Table 4.4 Security and decision logic used during authentication",
        ["Control", "Current Implementation", "Security Benefit", "Current Threshold / Rule"],
        [
            ["Password hashing", "Credentials stored as hashed values", "Prevents plaintext password exposure", "Werkzeug password hashing"],
            ["Claimant-only verification", "Identity check limited to claimed username", "Reduces false matches against other users", "Claimed-user embeddings only"],
            ["Multi-frame decision", "Three frames are captured and evaluated", "Avoids single-frame bypass or random false acceptance", "Majority-based success logic"],
            ["Weak live retry handling", "Borderline live scores return retry instead of hard failure", "Improves usability under mobile lighting variation", "LOGIN_MIN_REAL_CONF = 0.72"],
            ["Hard spoof rejection", "Very high spoof confidence is denied immediately", "Stops clear presentation attacks early", "LOGIN_HARD_SPOOF_CONF = 0.93"],
        ],
    )


def replace_training_section(doc: Document, split_paths: dict[str, Path]) -> None:
    lookup = paragraphs_by_text(doc)
    para = lookup["Figure 5.2: Training and validation history of the liveness model."][0]
    style_paragraph(
        para,
        "Figure 5.2: Detailed training behavior of the liveness model shown as separate plots for loss, validation accuracy, and learning rate schedule.",
        italic=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=11,
        first_line_indent=None,
        space_before=2,
        space_after=8,
    )

    current = para
    specs = [
        ("(a) Training and validation loss across epochs.", split_paths["loss"], 6.2),
        ("(b) Validation accuracy progression across epochs.", split_paths["accuracy"], 6.2),
        ("(c) Learning-rate schedule applied during optimization.", split_paths["lr"], 6.2),
    ]
    for caption, path, width in specs:
        img_p = insert_paragraph_after(current)
        clear_paragraph(img_p)
        img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        img_p.paragraph_format.space_before = Pt(4)
        img_p.paragraph_format.space_after = Pt(2)
        run = img_p.add_run()
        run.add_picture(str(path), width=Inches(width))

        cap_p = insert_paragraph_after(img_p)
        style_paragraph(
            cap_p,
            caption,
            italic=True,
            align=WD_ALIGN_PARAGRAPH.CENTER,
            size=10.5,
            first_line_indent=None,
            space_before=0,
            space_after=8,
        )
        current = cap_p


def main() -> None:
    split_paths = create_training_splits()
    doc = Document(str(DOCX_PATH))
    replace_workflow_section(doc)
    replace_architecture_section(doc)
    replace_training_section(doc, split_paths)
    doc.save(str(DOCX_PATH))
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
