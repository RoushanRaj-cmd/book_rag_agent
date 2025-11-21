import fitz
import re
import os
import json
from typing import List, Dict, Any
import numpy as np
import cv2
from PIL import Image


# ================================================================
# 1. BASIC PDF CLEANING UTILITIES
# ================================================================

def remove_headers_footers(text: str) -> str:
    """
    Remove common NCERT headers/footers like 'Science 10', 'Reprint 2019-20',
    'CHAPTER 1', page numbers, repeated chapter titles, etc.
    """
    patterns = [
        r"Science\s*\d*",
        r"Reprint\s*\d{4}-\d{2}",
        r"CHAPTER\s+\d+",
        r"Page\s*\d+",
        r"NCERT\s*",
    ]
    for p in patterns:
        text = re.sub(p, "", text)

    # Line-level cleanup: chapter title + naked page numbers
    lines = text.splitlines()
    cleaned = []
    for ln in lines:
        stripped = ln.strip()
        # Standalone chapter title lines
        if stripped == "Chemical Reactions and Equations":
            continue
        # Standalone 1–3 digit page numbers
        if re.fullmatch(r"\d{1,3}", stripped):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)

# ================================================================
# 2. REMOVE FIGURE / IMAGE CAPTIONS (NOISE FOR LLM)
# ================================================================

FIGURE_CAPTION_RE = re.compile(
    r"(Figure\s*\d+\.?\d*.*"
    r"|Heating of.*"
    r"|Burning of.*"
    r"|shown in.*"
    r"|watch[- ]glass.*"
    r"|diagrammatic.*"
    r"|photograph.*"
    r"|diagram shows.*"
    r"|as shown.*)",
    re.IGNORECASE,
)

def remove_figure_captions(lines: List[str]) -> List[str]:
    """
    Drop obvious figure/caption lines.
    """
    cleaned = []
    for ln in lines:
        if FIGURE_CAPTION_RE.search(ln):
            continue
        cleaned.append(ln)
    return cleaned

# ================================================================
# 3. COLLAPSE DUPLICATE LINES
# ================================================================

def collapse_duplicate_lines(lines: List[str]) -> List[str]:
    """
    Remove exactly repeated consecutive lines or trivial duplicates.
    """
    result = []
    prev = None
    for ln in lines:
        stripped = ln.strip()
        if stripped == prev and stripped != "":
            continue
        result.append(ln)
        prev = stripped
    return result

# ================================================================
# 4. FIX BROKEN WORDS
# ================================================================

def fix_broken_words(text: str) -> str:
    """
    Fix word splits like 'decompo-\\nsition' -> 'decomposition'.
    """
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    return text

# ================================================================
# 5. MERGE PARAGRAPH LINES
# ================================================================

def merge_paragraphs(text: str) -> str:
    """
    Merge lines inside a block into paragraphs.
    """
    lines = text.splitlines()
    merged_lines = []
    buffer = ""

    def flush_buffer():
        nonlocal buffer, merged_lines
        if buffer.strip():
            merged_lines.append(buffer.strip())
        buffer = ""

    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            flush_buffer()
            continue
        if not buffer:
            buffer = stripped
        else:
            if re.search(r"[\.?!:;]$", buffer):
                buffer += "\n" + stripped
            else:
                buffer += " " + stripped

    flush_buffer()
    return "\n\n".join(merged_lines)

# ================================================================
# 6. BLOCK DETECTION: SECTIONS, SUBSECTIONS, ACTIVITIES, QUESTIONS, TABLES
# ================================================================

SECTION_HEADING_RE = re.compile(r"^(\d+\.\d+)\s+.+")  # e.g., "1.1 Chemical Reactions"
SUBSECTION_HEADING_RE = re.compile(r"^(\d+\.\d+\.\d+)\s+.+")  # e.g., "1.1.1 Writing ..."
CHAPTER_HEADING_RE = re.compile(r"^CHAPTER\s+\d+", re.IGNORECASE)
ACTIVITY_RE = re.compile(r"^(Activity\s+\d+\.?\d*)", re.IGNORECASE)
INLINE_QUESTION_RE = re.compile(
    r"^(Q\.\s+|Q\d+\.|\(?[ivx]+\)|\d+\)|Questions\s*:)", re.IGNORECASE
)
TABLE_HEADER_RE = re.compile(
    r"(Element\s+Number of atoms|Atoms of\s+In reactants\s+In products)",
    re.IGNORECASE,
)

def classify_line(line: str) -> str:
    """
    Classify a line as: chapter_heading, section_heading, subsection_heading,
    activity, question_inline, table_header, summary_heading, exercises_heading,
    normal, or blank.
    """
    stripped = line.strip()
    if not stripped:
        return "blank"
    if CHAPTER_HEADING_RE.match(stripped):
        return "chapter_heading"
    if SECTION_HEADING_RE.match(stripped):
        return "section_heading"
    if SUBSECTION_HEADING_RE.match(stripped):
        return "subsection_heading"
    if ACTIVITY_RE.match(stripped):
        return "activity"
    if TABLE_HEADER_RE.search(stripped):
        return "table_header"
    if stripped.lower().startswith("what you have learnt"):
        return "summary_heading"
    if "EXERCISES" in stripped.replace(" ", "").upper():
        return "exercises_heading"
    if INLINE_QUESTION_RE.match(stripped) or stripped.endswith("?"):
        return "question_inline"
    return "normal"

# ================================================================
# 7. EXISTING SECTION / CHUNK LOGIC (YOUR WORKING CODE)
def build_sections_from_lines(lines: List[str]) -> List[Dict[str, Any]]:
    """
    Build a list of 'section' objects from cleaned lines.
    Each section:
        {
          "section_id": str,
          "title": str,
          "blocks": [
              {"type": "paragraph", "text": "..."},
              {"type": "subheading", "label": "1.1.1", "text": "Writing a Chemical Equation"},
              {"type": "activity", "label": "Activity 1.1", "text": "..."},
              {"type": "question_inline", "text": "..."},
              {"type": "table_raw", "text": "..."},
              ...
          ]
        }
    """
    sections: List[Dict[str, Any]] = []
    current_section: Dict[str, Any] = None
    current_block: Dict[str, Any] = None

    def flush_block():
        nonlocal current_block, current_section
        if current_section and current_block and str(current_block.get("text", "")).strip():
            current_section["blocks"].append(current_block)
        current_block = None

    for idx, ln in enumerate(lines):
        kind = classify_line(ln)
        stripped = ln.strip()

        # Ignore chapter headings
        if kind == "chapter_heading":
            continue

        # New section
        if kind == "section_heading":
            flush_block()
            # Finish previous section
            if current_section:
                sections.append(current_section)

            m = SECTION_HEADING_RE.match(stripped)
            if m:
                sec_id = m.group(1)
                title_text = stripped
            else:
                sec_id = ""
                title_text = stripped

            current_section = {
                "section_id": sec_id,
                "title": title_text,
                "blocks": []
            }
            continue

        # If we haven't hit a section yet, skip front matter
        if current_section is None:
            continue

        # Subsection heading
        if kind == "subsection_heading":
            flush_block()
            m = SUBSECTION_HEADING_RE.match(stripped)
            if m:
                sub_id = m.group(1)
                sub_text = stripped[len(sub_id):].strip()
            else:
                sub_id = ""
                sub_text = stripped
            current_block = {
                "type": "subheading",
                "label": sub_id,
                "text": sub_text
            }
            flush_block()
            continue

        # Summary heading ("What you have learnt")
        if kind == "summary_heading":
            flush_block()
            current_block = {
                "type": "subheading",
                "label": "SUMMARY",
                "text": stripped
            }
            flush_block()
            continue

        # Exercises heading
        if kind == "exercises_heading":
            flush_block()
            current_block = {
                "type": "subheading",
                "label": "EXERCISES",
                "text": "Exercises"
            }
            flush_block()
            continue

        # Activity start
        if kind == "activity":
            flush_block()
            m = ACTIVITY_RE.match(stripped)
            if m:
                label = m.group(1)          # e.g. "Activity 1.1"
                rest = stripped[len(label):].strip()
            else:
                label = stripped
                rest = ""
            current_block = {
                "type": "activity",
                "label": label,
                "text": rest
            }
            continue

        # Table header
        if kind == "table_header":
            flush_block()
            table_lines = [stripped]
            j = idx + 1
            while j < len(lines):
                nxt = lines[j].strip()
                if not nxt:
                    break
                nxt_kind = classify_line(nxt)
                if nxt_kind in ("section_heading", "subsection_heading",
                                "activity", "chapter_heading",
                                "summary_heading", "exercises_heading"):
                    break
                table_lines.append(nxt)
                j += 1
            current_block = {
                "type": "table_raw",
                "text": "\n".join(table_lines)
            }
            flush_block()
            continue

        # Inline question or "(i)/(ii)" row labels
        if kind == "question_inline":
            # Handle tiny "(i)", "(ii)" that belong to next line
            if stripped in ("(i)", "(ii)", "(iii)"):
                # Peek next line
                if idx + 1 < len(lines):
                    nxt = lines[idx + 1].strip()
                    if nxt:
                        # merge with next as a paragraph-like text
                        flush_block()
                        current_block = {
                            "type": "paragraph",
                            "text": f"{stripped} {nxt}"
                        }
                        # skip consumption of next inside main loop; easier to let it be appended
                        continue

            flush_block()
            current_block = {
                "type": "question_inline",
                "text": stripped
            }
            flush_block()
            continue

        # Blank line
        if kind == "blank":
            if current_block and current_block.get("type") == "paragraph":
                flush_block()
            continue

        # Normal content: either paragraph or continuation of activity
        if current_block is None:
            current_block = {
                "type": "paragraph",
                "text": stripped
            }
        else:
            btype = current_block.get("type")
            if btype in ("paragraph", "activity"):
                current_block["text"] += " " + stripped
            else:
                flush_block()
                current_block = {
                    "type": "paragraph",
                    "text": stripped
                }

    # Flush last block and section
    if current_section:
        if current_block and str(current_block.get("text", "")).strip():
            current_section["blocks"].append(current_block)
        sections.append(current_section)

    # --------- post-process: merge duplicate section_ids (like 1.1 twice) ---------
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for sec in sections:
        sid = sec.get("section_id") or sec.get("title")
        if sid in merged:
            # merge titles crudely: keep first, but append extra words if title is very short
            existing = merged[sid]
            if len(existing["title"].split()) < len(sec["title"].split()):
                existing["title"] = sec["title"]
            existing["blocks"].extend(sec.get("blocks", []))
        else:
            merged[sid] = {
                "section_id": sec.get("section_id"),
                "title": sec.get("title"),
                "blocks": list(sec.get("blocks", []))
            }
            order.append(sid)

    final_sections = [merged[sid] for sid in order]
    return final_sections

# ================================================================
# 8. FIGURE SCREENSHOT EXTRACTION (FROM Image_Extraction.py)
# ================================================================

def sanitize_filename(text: str, max_len: int = 80) -> str:
    """Make caption safe as filename."""
    text = re.sub(r"[^0-9A-Za-z _.-]+", "", text).strip()
    text = re.sub(r"\s+", "_", text)
    if not text:
        text = "image"
    return text[:max_len]

def find_figure_regions(page: fitz.Page, caption_pattern: str = r"Figure\s+\d+\.?\d*"):
    """
    Find all text blocks matching caption pattern and expand bbox upwards
    to include the figure above it.
    Returns list of (caption_text, expanded_bbox, page_number).
    """
    text_dict = page.get_text("dict")
    figures = []
    pattern = re.compile(caption_pattern, re.IGNORECASE)

    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:  # skip non-text blocks
            continue

        block_text = ""
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                block_text += span.get("text", "") + " "
        block_text = block_text.strip()

        if not block_text:
            continue

        m = pattern.search(block_text)
        if m:
            # Use the block bbox as caption bbox
            bbox = block.get("bbox")
            if not bbox:
                continue
            x0, y0, x1, y1 = bbox

            # Expand upwards by some margin to capture the figure above caption
            # Tune this 'height' if needed (depends on page layout)
            height = (y1 - y0) * 4  # 4x caption height above
            expanded_y0 = max(0, y0 - height)
            expanded_bbox = fitz.Rect(x0, expanded_y0, x1, y1)

            figures.append(
                {
                    "caption": block_text,
                    "bbox": expanded_bbox,
                    "page_number": page.number + 1,
                }
            )
    return figures

def extract_figures(pdf_path: str, out_dir: str = "data/figures", zoom: float = 2.5):
    """
    Extract high-resolution screenshots of regions above figure captions
    like 'Figure 1.2', with dynamic height based on non-white content.
    Saves PNGs and returns metadata list.
    """
    os.makedirs(out_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    all_meta = []

    for page in doc:
        page_figs = find_figure_regions(page, caption_pattern=r"Figure\s+\d+\.?\d*")
        page_rect = page.rect

        for idx, fig in enumerate(page_figs):
            caption = fig["caption"]
            cap_rect: fitz.Rect = fig["bbox"]
            page_number = fig["page_number"]

            # ---- 1) Generous initial clip in PDF coords ----
            margin_x = (cap_rect.x1 - cap_rect.x0) * 0.15
            x0 = max(page_rect.x0, cap_rect.x0 - margin_x)
            x1 = min(page_rect.x1, cap_rect.x1 + margin_x)

            max_height = page_rect.height * 0.6
            y0 = max(page_rect.y0, cap_rect.y0 - max_height)
            y1 = cap_rect.y1

            coarse_clip = fitz.Rect(x0, y0, x1, y1)

            # ---- 2) Render coarse region ----
            mat = fitz.Matrix(zoom, zoom)
            coarse_pix = page.get_pixmap(matrix=mat, clip=coarse_clip)

            w = coarse_pix.width
            h = coarse_pix.height
            n = coarse_pix.n
            arr = np.frombuffer(coarse_pix.samples, dtype=np.uint8).reshape(h, w, n)

            if n >= 3:
                gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            else:
                gray = arr[:, :, 0].astype(float)

            thresh = 245
            row_means = gray.mean(axis=1)
            white_rows = row_means > thresh

            # first non-white row from top
            top_idx = 0
            for r in range(h):
                if not white_rows[r]:
                    top_idx = r
                    break

            # last non-white row from bottom
            bottom_idx = h - 1
            for r in range(h - 1, -1, -1):
                if not white_rows[r]:
                    bottom_idx = r
                    break

            if bottom_idx <= top_idx:
                top_idx = 0
                bottom_idx = h - 1

            # ---- 3) Map tight rows back to PDF coords ----
            pdf_h = coarse_clip.y1 - coarse_clip.y0
            unit_per_pix = pdf_h / h
            tight_y0 = y0 + top_idx * unit_per_pix
            tight_y1 = y0 + (bottom_idx + 1) * unit_per_pix

            tight_clip = fitz.Rect(x0, tight_y0, x1, tight_y1)

            # ---- 4) Re-render page with tight clip ----
            tight_pix = page.get_pixmap(matrix=mat, clip=tight_clip)

            base_name = sanitize_filename(caption)
            file_name = f"p{page_number}_{base_name}_{idx+1}.png"
            file_path = os.path.join(out_dir, file_name)
            tight_pix.save(file_path)

            all_meta.append(
                {
                    "page": page_number,
                    "caption": caption,
                    "bbox": [tight_clip.x0, tight_clip.y0, tight_clip.x1, tight_clip.y1],
                    "path": file_path,
                }
            )

    return all_meta


# ================================================================
# 9. MAIN – YOUR EXISTING TEXT PIPELINE + NEW FIGURE EXTRACTION
# ================================================================

if __name__ == "__main__":
    PDF_PATH = "data/raw/Chemical Reactions.pdf"  
    OUTPUT_DIR = "data/processed"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    doc = fitz.open(PDF_PATH)
    pages_text = [page.get_text("text") for page in doc]
    full_text = "\n".join(pages_text)

    full_text = remove_headers_footers(full_text)
    full_text = fix_broken_words(full_text)
    lines = full_text.splitlines()
    lines = collapse_duplicate_lines(lines)
    lines = remove_figure_captions(lines)

    sections = build_sections_from_lines(lines)

    json_out = os.path.join(OUTPUT_DIR, "sections_structured.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(sections, f, ensure_ascii=False, indent=2)

    figures_meta = extract_figures(PDF_PATH, out_dir="data/figures", zoom=2.5)
    fig_json = os.path.join(OUTPUT_DIR, "figures_metadata.json")
    with open(fig_json, "w", encoding="utf-8") as f:
        json.dump(figures_meta, f, ensure_ascii=False, indent=2)

    print(f"Extracted {len(sections)} logical sections.")
    print(f"Structured text JSON written to: {json_out}")
    print(f"Chunked text files written to: {OUTPUT_DIR}")
    print(f"Extracted {len(figures_meta)} figure images to data/figures/")
    print(f"Figure metadata JSON written to: {fig_json}")
