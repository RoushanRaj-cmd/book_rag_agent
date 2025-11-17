# import fitz
# import re
# import os

# OUTPUT_DIR = "data/processed"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # --------------------------
# # 1. Remove headers/footers
# # --------------------------

# HEADER_PATTERNS = [
#     r"Science\s*\d*", 
#     r"Reprint\s*\d{4}-\d{2}",
#     r"CHAPTER\s+\d+",
# ]

# FOOTER_PATTERNS = [
#     r"Page\s*\d+",
#     r"Science\s*\d+",
# ]

# HEADER_RE = re.compile("|".join(HEADER_PATTERNS))
# FOOTER_RE = re.compile("|".join(FOOTER_PATTERNS))


# # --------------------------
# # 2. Clean figure/activity duplication
# # --------------------------

# def normalize_labels(text):
#     # Fix repeated Activity/Figure labels
#     text = re.sub(r"(Activity\s*\d+\.\d+)\s*\1+", r"\1", text)
#     text = re.sub(r"(Figure\s*\d+\.\d+)\s*\1+", r"\1", text)

#     # Remove standalone figure labels (we don’t want images in RAG)
#     text = re.sub(r"Figure\s*\d+\.\d+.*", "", text)

#     return text


# # --------------------------
# # 3. Merge broken lines
# # --------------------------

# def merge_lines(text):
#     # Remove hyphenated line breaks (word- \n continuation)
#     text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

#     # Merge lines that are not starting new sections or lists
#     text = re.sub(r"(?<![\.\?\!])\n(?=[a-z])", " ", text)
#     text = re.sub(r"\n{2,}", "\n\n", text)
#     return text


# # --------------------------
# # 4. Full cleaning function
# # --------------------------

# def clean_ncert(text):
#     # Step 1: Remove headers/footers
#     cleaned_pages = []
#     for page in text.split("\n"):
#         if HEADER_RE.search(page): continue
#         if FOOTER_RE.search(page): continue
#         cleaned_pages.append(page)

#     text = "\n".join(cleaned_pages)

#     # Step 2: Remove duplicated labels
#     text = normalize_labels(text)

#     # Step 3: Remove random extra spacing
#     text = re.sub(r"\s{3,}", " ", text)

#     # Step 4: Merge lines smartly
#     text = merge_lines(text)

#     # Step 5: Trim
#     return text.strip()


# # --------------------------
# # 5. Main routine
# # --------------------------

# PDF_PATH = "data/raw/Chemical Reactions.pdf"

# doc = fitz.open(PDF_PATH)
# raw_pages = [page.get_text("text") for page in doc]

# raw_text = "\n".join(raw_pages)
# clean_text = clean_ncert(raw_text)

# with open(os.path.join(OUTPUT_DIR, "clean_extracted.txt"), "w", encoding="utf-8") as f:
#     f.write(clean_text)

# print("✔ Extraction complete.\nSaved: raw_extracted.txt and clean_extracted.txt")

import fitz
import re
import os

# ================================================================
# 1. BASIC PDF CLEANING UTILITIES
# ================================================================

def remove_headers_footers(text):
    patterns = [
        r"Science\s*\d*",                  
        r"Reprint\s*\d{4}-\d{2}",          
        r"CHAPTER\s+\d+",                 
        r"Page\s*\d+",                     
    ]
    for p in patterns:
        text = re.sub(p, "", text)
    return text


# ================================================================
# 2. REMOVE FIGURE / IMAGE CAPTIONS
# ================================================================

FIGURE_CAPTION_RE = re.compile(
    r"(Figure\s*\d+\.?\d*.*|Heating of.*|Burning of.*|shown in.*|watch-glass.*)",
    re.IGNORECASE
)

def remove_figure_captions(lines):
    cleaned = []
    for ln in lines:
        if FIGURE_CAPTION_RE.search(ln):
            continue
        cleaned.append(ln)
    return cleaned


# ================================================================
# 3. COLLAPSE DUPLICATE LINES (Option A)
# ================================================================

def collapse_duplicate_lines(lines):
    result = []
    prev = None
    for ln in lines:
        if ln.strip() == prev:
            continue
        result.append(ln)
        prev = ln.strip()
    return result


# ================================================================
# 4. FIX BROKEN WORDS + HEADING FRAGMENTS
# ================================================================

def fix_broken_words(text):
    # Remove hyphenated word splits: "decompo-\nsition" → "decomposition"
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    return text

def merge_heading_fragments(lines):
    merged = []
    buffer = ""

    for ln in lines:
        stripped = ln.strip()

        # Check if it’s likely a fragmented heading line
        if stripped.isupper() or stripped.replace(" ", "").isalpha():
            if buffer:
                buffer += " " + stripped
            else:
                buffer = stripped
            continue

        # Emit merged heading
        if buffer:
            merged.append(buffer)
            buffer = ""

        merged.append(ln)

    if buffer:
        merged.append(buffer)

    return merged


# ================================================================
# 5. MERGE PARAGRAPH LINES INTO CLEAN PARAGRAPHS
# ================================================================

def merge_paragraphs(text):
    # Merge lines inside paragraphs:
    text = re.sub(r"(?<![.!?])\n(?=[a-z])", " ", text)

    # Normalize paragraph spacing
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


# ================================================================
# 6. COMPLETE CLEANING PIPELINE
# ================================================================

def clean_extracted_text(raw_text):
    raw_text = remove_headers_footers(raw_text)
    raw_text = fix_broken_words(raw_text)

    lines = [ln for ln in raw_text.split("\n") if ln.strip()]

    lines = collapse_duplicate_lines(lines)
    lines = remove_figure_captions(lines)
    lines = merge_heading_fragments(lines)

    cleaned = "\n".join(lines)
    cleaned = merge_paragraphs(cleaned)

    return cleaned.strip()


# ================================================================
# 7. MAIN EXECUTION
# ================================================================

def extract_ncert_pdf(pdf_path, output_path):
    doc = fitz.open(pdf_path)
    raw_pages = [page.get_text("text") for page in doc]
    raw_text = "\n".join(raw_pages)

    cleaned = clean_extracted_text(raw_text)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned)

    print("Extraction complete!")
    print("Saved at:", output_path)


# ================================================================
# 8. RUN
# ================================================================

if __name__ == "__main__":
    extract_ncert_pdf(
        pdf_path="data/raw/Chemical Reactions.pdf",
        output_path="data/processed/ncert_clean_text.txt"
    )
