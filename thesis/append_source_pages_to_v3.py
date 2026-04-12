from __future__ import annotations

import shutil
import tempfile
import zipfile
from copy import deepcopy
import mimetypes
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent.parent
SOURCE_DOCX = ROOT / "msc_thesis_.docx"
TARGET_DOCX = ROOT / "thesis" / "msc_thesis_body_ready_v3.docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
}

CT_NS = {"ct": "http://schemas.openxmlformats.org/package/2006/content-types"}


def qn(prefix: str, tag: str) -> str:
    return f"{{{NS[prefix]}}}{tag}"


def page_break_paragraph() -> ET.Element:
    return ET.fromstring(
        '<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:r><w:br w:type="page"/></w:r>'
        "</w:p>"
    )


def load_xml(path: Path) -> ET.ElementTree:
    return ET.parse(path)


def save_xml(tree: ET.ElementTree, path: Path) -> None:
    tree.write(path, encoding="utf-8", xml_declaration=True)


def source_pages(body: ET.Element) -> dict[int, list[ET.Element]]:
    pages: dict[int, list[ET.Element]] = {}
    current_page = 1

    for child in list(body):
        if child.tag == qn("w", "sectPr"):
            continue

        pages.setdefault(current_page, []).append(deepcopy(child))

        breaks = child.findall(".//w:br[@w:type='page']", NS)
        if breaks:
            current_page += len(breaks)

    return pages


def read_relationships(rels_root: ET.Element) -> dict[str, dict[str, str]]:
    data: dict[str, dict[str, str]] = {}
    for rel in rels_root.findall("rel:Relationship", NS):
        rel_id = rel.get("Id")
        if not rel_id:
            continue
        data[rel_id] = {
            "Type": rel.get("Type", ""),
            "Target": rel.get("Target", ""),
            "TargetMode": rel.get("TargetMode", ""),
        }
    return data


def next_rel_id(rels_root: ET.Element) -> str:
    max_id = 0
    for rel in rels_root.findall("rel:Relationship", NS):
        rel_id = rel.get("Id", "")
        if rel_id.startswith("rId"):
            suffix = rel_id[3:]
            if suffix.isdigit():
                max_id = max(max_id, int(suffix))
    return f"rId{max_id + 1}"


def unique_target_path(word_dir: Path, target: str) -> str:
    target = target.replace("\\", "/")
    candidate = word_dir / target
    if not candidate.exists():
        return target

    p = Path(target)
    stem = p.stem
    suffix = p.suffix
    parent = p.parent
    idx = 1
    while True:
        new_name = f"{stem}_copy{idx}{suffix}"
        rel_target = str(parent / new_name).replace("\\", "/")
        if not (word_dir / rel_target).exists():
            return rel_target
        idx += 1


def copy_internal_target(src_word_dir: Path, tgt_word_dir: Path, target: str) -> str:
    target = target.replace("\\", "/")

    if target.startswith("/") or target.startswith("http://") or target.startswith("https://"):
        return target

    src_path = (src_word_dir / target).resolve()
    if not src_path.exists():
        return target

    rel_target = unique_target_path(tgt_word_dir, target)
    dst_path = tgt_word_dir / rel_target
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)
    return rel_target


def remap_element_relationships(
    element: ET.Element,
    src_rels: dict[str, dict[str, str]],
    tgt_rels_root: ET.Element,
    src_word_dir: Path,
    tgt_word_dir: Path,
    rel_id_cache: dict[str, str],
) -> None:
    rel_attrs = [
        (qn("r", "embed")),
        (qn("r", "id")),
        (qn("r", "link")),
    ]

    for node in element.iter():
        for attr in rel_attrs:
            old_id = node.attrib.get(attr)
            if not old_id or old_id not in src_rels:
                continue

            if old_id in rel_id_cache:
                node.set(attr, rel_id_cache[old_id])
                continue

            src_rel = src_rels[old_id]
            new_id = next_rel_id(tgt_rels_root)
            new_target = src_rel["Target"]
            target_mode = src_rel["TargetMode"]

            if target_mode != "External":
                new_target = copy_internal_target(src_word_dir, tgt_word_dir, new_target)

            rel_el = ET.SubElement(tgt_rels_root, qn("rel", "Relationship"))
            rel_el.set("Id", new_id)
            rel_el.set("Type", src_rel["Type"])
            rel_el.set("Target", new_target)
            if target_mode:
                rel_el.set("TargetMode", target_mode)

            rel_id_cache[old_id] = new_id
            node.set(attr, new_id)


def insert_blocks_at_front(tgt_body: ET.Element, blocks: list[ET.Element]) -> None:
    insert_idx = 0
    for block in blocks:
        tgt_body.insert(insert_idx, block)
        insert_idx += 1


def insert_blocks_at_end(tgt_body: ET.Element, blocks: list[ET.Element]) -> None:
    children = list(tgt_body)
    sect_idx = len(children)
    for idx, child in enumerate(children):
        if child.tag == qn("w", "sectPr"):
            sect_idx = idx
            break

    insert_idx = sect_idx
    for block in blocks:
        tgt_body.insert(insert_idx, block)
        insert_idx += 1


def rezip_folder(folder: Path, output_docx: Path) -> None:
    with zipfile.ZipFile(output_docx, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in folder.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(folder).as_posix())


def media_content_type(ext: str) -> str:
    ext = ext.lower().lstrip(".")
    fixed = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "bmp": "image/bmp",
        "tif": "image/tiff",
        "tiff": "image/tiff",
        "wmf": "image/x-wmf",
        "emf": "image/x-emf",
        "svg": "image/svg+xml",
    }
    if ext in fixed:
        return fixed[ext]
    guessed, _ = mimetypes.guess_type(f"x.{ext}")
    return guessed or "application/octet-stream"


def ensure_content_types_for_media(unzip_root: Path) -> None:
    content_types_xml = unzip_root / "[Content_Types].xml"
    media_dir = unzip_root / "word" / "media"
    if not content_types_xml.exists() or not media_dir.exists():
        return

    tree = load_xml(content_types_xml)
    root = tree.getroot()

    existing_exts = set()
    for node in root.findall("ct:Default", CT_NS):
        ext = node.get("Extension")
        if ext:
            existing_exts.add(ext.lower())

    discovered_exts = set()
    for f in media_dir.rglob("*"):
        if f.is_file() and f.suffix:
            discovered_exts.add(f.suffix.lower().lstrip("."))

    for ext in sorted(discovered_exts):
        if ext in existing_exts:
            continue
        default = ET.SubElement(root, qn("ct", "Default"))
        default.set("Extension", ext)
        default.set("ContentType", media_content_type(ext))

    save_xml(tree, content_types_xml)


def main() -> None:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(f"Missing source docx: {SOURCE_DOCX}")
    if not TARGET_DOCX.exists():
        raise FileNotFoundError(f"Missing target docx: {TARGET_DOCX}")

    backup = TARGET_DOCX.with_name(TARGET_DOCX.stem + "_before_page_merge.docx")
    shutil.copy2(TARGET_DOCX, backup)

    with tempfile.TemporaryDirectory() as src_tmp, tempfile.TemporaryDirectory() as tgt_tmp:
        src_dir = Path(src_tmp)
        tgt_dir = Path(tgt_tmp)

        with zipfile.ZipFile(SOURCE_DOCX, "r") as src_zip:
            src_zip.extractall(src_dir)
        with zipfile.ZipFile(TARGET_DOCX, "r") as tgt_zip:
            tgt_zip.extractall(tgt_dir)

        src_doc_xml = src_dir / "word" / "document.xml"
        tgt_doc_xml = tgt_dir / "word" / "document.xml"
        src_rels_xml = src_dir / "word" / "_rels" / "document.xml.rels"
        tgt_rels_xml = tgt_dir / "word" / "_rels" / "document.xml.rels"

        src_doc_tree = load_xml(src_doc_xml)
        tgt_doc_tree = load_xml(tgt_doc_xml)
        src_rels_tree = load_xml(src_rels_xml)
        tgt_rels_tree = load_xml(tgt_rels_xml)

        src_body = src_doc_tree.getroot().find("w:body", NS)
        tgt_body = tgt_doc_tree.getroot().find("w:body", NS)
        if src_body is None or tgt_body is None:
            raise RuntimeError("Could not find document body in source or target")

        pages = source_pages(src_body)
        if not pages:
            raise RuntimeError("No page content found in source document")

        max_page = max(pages.keys())
        front_blocks = []
        for page_no in (1, 2, 3):
            front_blocks.extend(deepcopy(p) for p in pages.get(page_no, []))

        tail_blocks = [deepcopy(p) for p in pages.get(max_page, [])]

        # Ensure separated insertion points.
        if front_blocks:
            front_blocks.append(page_break_paragraph())
        if tail_blocks:
            tail_blocks.insert(0, page_break_paragraph())

        src_rels = read_relationships(src_rels_tree.getroot())
        tgt_rels_root = tgt_rels_tree.getroot()
        rel_id_cache: dict[str, str] = {}

        src_word_dir = src_dir / "word"
        tgt_word_dir = tgt_dir / "word"

        for block in front_blocks + tail_blocks:
            remap_element_relationships(
                block,
                src_rels,
                tgt_rels_root,
                src_word_dir,
                tgt_word_dir,
                rel_id_cache,
            )

        insert_blocks_at_front(tgt_body, front_blocks)
        insert_blocks_at_end(tgt_body, tail_blocks)

        save_xml(tgt_doc_tree, tgt_doc_xml)
        save_xml(tgt_rels_tree, tgt_rels_xml)
        ensure_content_types_for_media(tgt_dir)

        rezip_folder(tgt_dir, TARGET_DOCX)

    print(f"Updated: {TARGET_DOCX}")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
