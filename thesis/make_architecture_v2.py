from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "System_Architecture_Diagram_v2.png"
OUT_WORD = ROOT / "System_Architecture_Diagram_v2_word.png"

W, H = 2200, 1500
BG = "#F7FAFE"
NAVY = "#173B63"
BLUE = "#2F6DA4"
TEAL = "#2F8C82"
INDIGO = "#5A67D8"
ORANGE = "#D97706"
GREEN = "#2F855A"
RED = "#C53030"
SLATE = "#334155"
BORDER = "#B8C9DC"
CARD = "#FFFFFF"
MUTED = "#5C708A"
MUTED_STRONG = "#4A5F79"


def font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates += [
            Path(r"C:\Windows\Fonts\segoeuib.ttf"),
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
        ]
    candidates += [
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def rounded(draw, box, radius=24, fill=CARD, outline=BORDER, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def centered(draw, xy, text, fnt, fill=SLATE):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    x = xy[0] - (bbox[2] - bbox[0]) / 2
    y = xy[1] - (bbox[3] - bbox[1]) / 2
    draw.text((x, y), text, font=fnt, fill=fill)


def text_size(draw, text, fnt):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def fit_with_ellipsis(draw, text, fnt, max_width):
    if text_size(draw, text, fnt)[0] <= max_width:
        return text

    words = text.split()
    while words:
        candidate = " ".join(words).rstrip() + "..."
        if text_size(draw, candidate, fnt)[0] <= max_width:
            return candidate
        words.pop()

    raw = text.strip()
    for i in range(len(raw), 0, -1):
        candidate = raw[:i].rstrip() + "..."
        if text_size(draw, candidate, fnt)[0] <= max_width:
            return candidate
    return "..."


def wrap_by_width(draw, text, fnt, max_width, max_lines):
    if not text:
        return []

    words = text.split()
    if not words:
        return []

    lines = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if text_size(draw, candidate, fnt)[0] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)

    if len(lines) <= max_lines:
        return lines

    kept = lines[: max_lines - 1]
    tail = " ".join(lines[max_lines - 1 :])
    kept.append(fit_with_ellipsis(draw, tail, fnt, max_width))
    return kept


def multiline_center(draw, box, title, subtitle="", title_fill=SLATE, sub_fill=MUTED_STRONG):
    x1, y1, x2, y2 = box

    # Keep text inside the card body while preserving readable typography.
    inner_pad_x = 18
    content_left = x1 + inner_pad_x
    content_right = x2 - inner_pad_x
    content_top = y1 + 22
    content_bottom = y2 - 12

    max_width = content_right - content_left
    max_height = content_bottom - content_top

    title_lines = [title]
    sub_lines = [subtitle] if subtitle else []
    title_font = font(18, True)
    sub_font = font(14, True)
    line_gap = 4
    section_gap = 8 if subtitle else 0

    found_fit = False
    for title_size in range(28, 17, -1):
        candidate_title_font = font(title_size, True)
        candidate_title_lines = wrap_by_width(draw, title, candidate_title_font, max_width, max_lines=2)
        title_line_h = text_size(draw, "Ag", candidate_title_font)[1]
        title_h = len(candidate_title_lines) * title_line_h + max(0, len(candidate_title_lines) - 1) * line_gap

        for sub_size in range(20, 13, -1):
            candidate_sub_font = font(sub_size, True)
            candidate_sub_lines = wrap_by_width(draw, subtitle, candidate_sub_font, max_width, max_lines=3) if subtitle else []
            sub_line_h = text_size(draw, "Ag", candidate_sub_font)[1]
            sub_h = len(candidate_sub_lines) * sub_line_h + max(0, len(candidate_sub_lines) - 1) * line_gap
            total_h = title_h + section_gap + sub_h

            if total_h <= max_height:
                title_font = candidate_title_font
                sub_font = candidate_sub_font
                title_lines = candidate_title_lines
                sub_lines = candidate_sub_lines
                found_fit = True
                break

        if found_fit:
            break

    title_line_h = text_size(draw, "Ag", title_font)[1]
    sub_line_h = text_size(draw, "Ag", sub_font)[1]
    title_h = len(title_lines) * title_line_h + max(0, len(title_lines) - 1) * line_gap
    sub_h = len(sub_lines) * sub_line_h + max(0, len(sub_lines) - 1) * line_gap
    total_h = title_h + (section_gap if sub_lines else 0) + sub_h

    cx = (x1 + x2) / 2
    cursor_y = ((content_top + content_bottom) / 2) - (total_h / 2)

    for line in title_lines:
        centered(draw, (cx, cursor_y + (title_line_h / 2)), line, title_font, title_fill)
        cursor_y += title_line_h + line_gap

    if sub_lines:
        cursor_y += section_gap - line_gap
        for line in sub_lines:
            centered(draw, (cx, cursor_y + (sub_line_h / 2)), line, sub_font, sub_fill)
            cursor_y += sub_line_h + line_gap


def lane(draw, box, title, accent):
    rounded(draw, box, radius=26, fill="#FDFEFF", outline=accent, width=4)
    x1, y1, x2, _ = box
    label_font = font(24, True)
    bbox = draw.textbbox((0, 0), title, font=label_font)
    label_w = (bbox[2] - bbox[0]) + 54
    draw.rounded_rectangle((x1 + 18, y1 + 16, x1 + 18 + label_w, y1 + 72), radius=18, fill=accent)
    draw.text((x1 + 36, y1 + 29), title, font=label_font, fill="white")


def card(draw, box, title, subtitle, accent):
    rounded(draw, box, radius=22, fill=CARD, outline=accent, width=4)
    draw.rectangle((box[0], box[1], box[2], box[1] + 12), fill=accent)
    multiline_center(draw, box, title, subtitle)


def arrow(draw, start, end, color=BLUE, width=6):
    draw.line([start, end], fill=color, width=width)
    arrow_head(draw, start, end, color=color)


def arrow_head(draw, start, end, color=BLUE):
    x1, y1 = start
    x2, y2 = end
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        pts = [(x2, y2), (x2 - 18 * direction, y2 - 10), (x2 - 18 * direction, y2 + 10)]
    else:
        direction = 1 if y2 > y1 else -1
        pts = [(x2, y2), (x2 - 10, y2 - 18 * direction), (x2 + 10, y2 - 18 * direction)]
    draw.polygon(pts, fill=color)


def arrow_path(draw, points, color=BLUE, width=6):
    if len(points) < 2:
        return
    for i in range(len(points) - 1):
        draw.line([points[i], points[i + 1]], fill=color, width=width)
    arrow_head(draw, points[-2], points[-1], color=color)


def build():
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Title
    centered(draw, (W / 2, 70), "LiveAuth System Architecture", font(48, True), NAVY)
    centered(
        draw,
        (W / 2, 124),
        "Updated runtime design for the final FastAPI + ResNet-18 + OpenFace implementation",
        font(25, True),
        MUTED_STRONG,
    )

    # Registration lane
    reg_lane = (70, 180, 2130, 640)
    lane(draw, reg_lane, "Registration Flow", BLUE)
    reg_y = 305
    boxes = [
        ((140, reg_y, 450, reg_y + 145), "User Details", "Name, username, password", BLUE),
        ((520, reg_y, 860, reg_y + 145), "Browser Capture", "5 compressed live frames", TEAL),
        ((930, reg_y, 1290, reg_y + 145), "FastAPI /register_live", "Validate form + decode uploads", INDIGO),
        ((1360, reg_y, 1720, reg_y + 145), "Live Enrollment Filter", "ResNet-18 keeps only valid live samples", ORANGE),
        ((1790, reg_y, 2070, reg_y + 145), "SQLite + File Store", "Hash password and save enrollment images", GREEN),
    ]
    for box, title, subtitle, accent in boxes:
        card(draw, box, title, subtitle, accent)
    for i in range(len(boxes) - 1):
        a = boxes[i][0]
        b = boxes[i + 1][0]
        arrow(draw, (a[2] + 15, (a[1] + a[3]) / 2), (b[0] - 15, (b[1] + b[3]) / 2))

    bottom_boxes = [
        ((430, 470, 860, 590), "OpenFace Encoding Refresh", "Generate claimant embeddings for the new account", INDIGO),
        ((960, 470, 1420, 590), "Inference Engine Reload", "Updated user becomes available for login immediately", TEAL),
    ]
    for box, title, subtitle, accent in bottom_boxes:
        card(draw, box, title, subtitle, accent)
    arrow(draw, ((boxes[4][0][0] + boxes[4][0][2]) / 2, boxes[4][0][3] + 15), ((bottom_boxes[0][0][0] + bottom_boxes[0][0][2]) / 2, bottom_boxes[0][0][1] - 15))
    arrow(draw, (bottom_boxes[0][0][2] + 15, (bottom_boxes[0][0][1] + bottom_boxes[0][0][3]) / 2), (bottom_boxes[1][0][0] - 15, (bottom_boxes[1][0][1] + bottom_boxes[1][0][3]) / 2))

    # Authentication lane
    auth_lane = (70, 700, 2130, 1380)
    lane(draw, auth_lane, "Authentication Flow", TEAL)
    top_y = 825
    auth_boxes = [
        ((130, top_y, 420, top_y + 135), "Credential Stage", "Username + password submitted", BLUE),
        ((490, top_y, 820, top_y + 135), "FastAPI /login", "SQLite password verification", INDIGO),
        ((890, top_y, 1210, top_y + 135), "Face Scan Stage", "Frontend captures 3 browser frames", TEAL),
        ((1280, top_y, 1570, top_y + 135), "Caffe SSD Detection", "Locate and crop face ROI", ORANGE),
        ((1640, top_y, 1960, top_y + 135), "ResNet-18 Liveness", "Predict real / spoof confidence", RED),
    ]
    for box, title, subtitle, accent in auth_boxes:
        card(draw, box, title, subtitle, accent)
    for i in range(len(auth_boxes) - 1):
        a = auth_boxes[i][0]
        b = auth_boxes[i + 1][0]
        arrow(draw, (a[2] + 15, (a[1] + a[3]) / 2), (b[0] - 15, (b[1] + b[3]) / 2), color=TEAL)

    mid_boxes = [
        ((320, 1050, 760, 1185), "OpenFace Claimant Match", "Compare live embedding only with the claimed user's stored embeddings", INDIGO),
        ((860, 1050, 1320, 1185), "Majority Decision Logic", "Accept successful frames, retry unstable ones, deny clear spoof attempts", BLUE),
        ((1420, 1050, 1880, 1185), "Session Outcome", "Create session and redirect to dashboard only after valid liveness + identity", GREEN),
    ]
    for box, title, subtitle, accent in mid_boxes:
        card(draw, box, title, subtitle, accent)
    auth_start_x = (auth_boxes[4][0][0] + auth_boxes[4][0][2]) / 2
    auth_start_y = auth_boxes[4][0][3] + 15
    mid_target_x = (mid_boxes[0][0][0] + mid_boxes[0][0][2]) / 2
    mid_target_y = mid_boxes[0][0][1] - 15
    elbow_y = mid_target_y - 22
    arrow_path(
        draw,
        [
            (auth_start_x, auth_start_y),
            (auth_start_x, elbow_y),
            (mid_target_x, elbow_y),
            (mid_target_x, mid_target_y),
        ],
        color=INDIGO,
    )
    arrow(draw, (mid_boxes[0][0][2] + 15, (mid_boxes[0][0][1] + mid_boxes[0][0][3]) / 2), (mid_boxes[1][0][0] - 15, (mid_boxes[1][0][1] + mid_boxes[1][0][3]) / 2), color=BLUE)
    arrow(draw, (mid_boxes[1][0][2] + 15, (mid_boxes[1][0][1] + mid_boxes[1][0][3]) / 2), (mid_boxes[2][0][0] - 15, (mid_boxes[2][0][1] + mid_boxes[2][0][3]) / 2), color=GREEN)

    # Runtime assets panel
    assets = (126, 1225, 2070, 1340)
    rounded(draw, assets, radius=20, fill="#EEF5FB", outline=BORDER, width=2)
    draw.text((150, 1248), "Runtime Assets:", font=font(24, True), fill=NAVY)
    asset_text = "SQLite users.db   |   enrolled image folders   |   encoded_faces.pickle   |   Caffe SSD model   |   TransferResNet checkpoint   |   OpenFace model"
    draw.text((360, 1249), asset_text, font=font(22, True), fill=SLATE)

    img.save(OUT, dpi=(300, 300))

    # Dedicated export for thesis insertion: higher pixel density and DPI metadata.
    word_img = img.resize((int(W * 1.5), int(H * 1.5)), Image.Resampling.LANCZOS)
    word_img.save(OUT_WORD, dpi=(600, 600), optimize=True)
    print(OUT)
    print(OUT_WORD)


if __name__ == "__main__":
    build()
