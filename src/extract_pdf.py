import fitz
import re
import os
import json
import cv2
import numpy as np
from typing import List, Dict, Any
from ultralytics import YOLO

# ================================================================
# 1. YOLO SEGMENTATION & ASSET EXTRACTION
# ================================================================

def run_yolo_segmentation(pdf_path: str, model_path: str, out_dir: str = "data/extracted", conf: float = 0.4):
    """
    Run YOLO on each page, save segmented assets, return detection metadata including MASKS.
    """
    os.makedirs(f"{out_dir}/images", exist_ok=True)
    os.makedirs(f"{out_dir}/equations", exist_ok=True)
    os.makedirs(f"{out_dir}/tables", exist_ok=True)
    os.makedirs(f"{out_dir}/activities", exist_ok=True)

    doc = fitz.open(pdf_path)
    model = YOLO(model_path)
    all_detections = []

    for page_num, page in enumerate(doc):
        # Render page to image
        pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5))
        img_path = f"/tmp/page_{page_num}.png"
        pix.save(img_path)

        # Run YOLO
        results = model.predict(source=img_path, conf=conf, verbose=False)
        r = results[0]

        img = cv2.imread(img_path)
        if img is None:
            continue
        H, W = img.shape[:2]

        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
        classes = r.boxes.cls.cpu().numpy() if r.boxes is not None else []
        names = model.names

        has_masks = hasattr(r, "masks") and r.masks is not None and r.masks.data is not None
        masks = r.masks.data.cpu().numpy() if has_masks else None

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)

            cls_idx = int(classes[i])
            class_name = names[cls_idx]

            # Skip if no mask
            if masks is None or i >= masks.shape[0]:
                continue

            mask_i = masks[i]
            if mask_i.dtype != np.uint8:
                mask_i = (mask_i.astype(np.uint8) * 255)

            if mask_i.shape != (H, W):
                mask_i = cv2.resize(mask_i, (W, H), interpolation=cv2.INTER_NEAREST)

            # Save cropped masked PNG
            crop = img[y1:y2, x1:x2]
            mask_crop = mask_i[y1:y2, x1:x2]
            
            if mask_crop.size == 0 or crop.size == 0:
                continue

            b, g, r_ch = cv2.split(crop)
            alpha = mask_crop
            if alpha.max() <= 1:
                alpha = (alpha * 255).astype(np.uint8)

            rgba = cv2.merge([b, g, r_ch, alpha])
            
            folder_map = {
                "image": "images",
                "equation": "equations", 
                "table": "tables",
                "activity": "activities"
            }
            folder = folder_map.get(class_name, "images")
            
            out_path = f"{out_dir}/{folder}/p{page_num+1}_{class_name}_{i}.png"
            cv2.imwrite(out_path, rgba)

            # Convert coordinates back to PDF scale
            zoom = 2.5
            pdf_x1, pdf_y1, pdf_x2, pdf_y2 = x1/zoom, y1/zoom, x2/zoom, y2/zoom
            
            all_detections.append({
                "page": page_num,
                "type": class_name,
                "bbox_pdf": [pdf_x1, pdf_y1, pdf_x2, pdf_y2],
                "mask_pixel": mask_i > 0,
                "zoom": zoom,
                "path": out_path,
                "element_id": f"p{page_num+1}_{class_name}_{i}"
            })

    return all_detections


# ================================================================
# 2. TEXT EXTRACTION WITH CENTER-IN-MASK CHECK
# ================================================================

def is_center_in_mask(span_bbox, detection_mask, zoom):
    """
    Check if the center of the text span falls inside the boolean mask.
    """
    x0, y0, x1, y1 = span_bbox
    
    # Calculate center in PDF coords
    cx_pdf = (x0 + x1) / 2
    cy_pdf = (y0 + y1) / 2
    
    # Convert to Pixel coords
    cx_pix = int(cx_pdf * zoom)
    cy_pix = int(cy_pdf * zoom)
    
    # Check bounds
    H, W = detection_mask.shape
    if 0 <= cx_pix < W and 0 <= cy_pix < H:
        return detection_mask[cy_pix, cx_pix]
    
    return False

def extract_text_with_flags(pdf_path: str, detections: List[Dict]) -> List[Dict]:
    """
    Extract text, skipping spans whose center point is inside a YOLO mask.
    """
    doc = fitz.open(pdf_path)
    pages_data = []

    detections_by_page = {}
    for det in detections:
        p = det["page"]
        if p not in detections_by_page:
            detections_by_page[p] = []
        detections_by_page[p].append(det)

    for page_num, page in enumerate(doc):
        page_detections = detections_by_page.get(page_num, [])
        text_dict = page.get_text("dict")
        
        content_items = []

        for block in text_dict.get("blocks", []):
            if block["type"] != 0: continue

            for line in block.get("lines", []):
                line_texts = []
                line_bbox = None

                for span in line.get("spans", []):
                    span_text = span.get("text", "").strip()
                    span_bbox = span.get("bbox")
                    
                    if not span_text: continue

                    # Check overlapping masks
                    is_inside_graphic = False
                    for det in page_detections:
                        # Optimization: First check if bbox overlaps at all
                        db = det["bbox_pdf"]
                        # Quick rect intersection check
                        if not (span_bbox[2] < db[0] or span_bbox[0] > db[2] or span_bbox[3] < db[1] or span_bbox[1] > db[3]):
                            # If rect overlaps, check center point against precise mask
                            if is_center_in_mask(span_bbox, det["mask_pixel"], det["zoom"]):
                                is_inside_graphic = True
                                break
                    
                    if not is_inside_graphic:
                        line_texts.append(span_text)
                        if line_bbox is None:
                            line_bbox = span_bbox
                        else:
                            line_bbox = (min(line_bbox[0], span_bbox[0]), min(line_bbox[1], span_bbox[1]),
                                         max(line_bbox[2], span_bbox[2]), max(line_bbox[3], span_bbox[3]))

                if line_texts:
                    content_items.append({
                        "type": "paragraph",
                        "text": " ".join(line_texts),
                        "y": line_bbox[1] if line_bbox else 0
                    })

        # Add Element Flags
        for det in page_detections:
            content_items.append({
                "type": "element_ref",
                "element_type": det["type"],
                "element_id": det["element_id"],
                "path": det["path"],
                "y": det["bbox_pdf"][1]
            })

        # Sort Top-to-Bottom
        content_items.sort(key=lambda x: x["y"])

        for item in content_items:
            item.pop("y", None)
        
        pages_data.append({
            "page": page_num + 1,
            "content": content_items
        })

    return pages_data


# ================================================================
# 3. TEXT CLEANING (EXISTING)
# ================================================================

def clean_text(text: str) -> str:
    # Remove headers/footers
    patterns = [r"Science\s*\d*", r"Reprint\s*\d{4}-\d{2}", r"CHAPTER\s+\d+", r"NCERT\s*", r"^\d+$"]
    for p in patterns:
        text = re.sub(p, "", text, flags=re.IGNORECASE)
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)  # Broken words
    return re.sub(r"\s+", " ", text).strip()

def merge_paragraphs(buffer: List[str]) -> List[str]:
    """Merge lines into full paragraphs."""
    if not buffer: return []
    merged = []
    current = ""
    for line in buffer:
        line = clean_text(line)
        if not line: continue
        
        if current and not re.search(r"[.!?:;]$", current):
            current += " " + line
        else:
            if current: merged.append(current)
            current = line
    if current: merged.append(current)
    return merged


# ================================================================
# 4. STRUCTURE: DOCUMENT -> CHAPTER -> SECTION -> CONTENT
# ================================================================

def structure_document(pages_data: List[Dict], doc_name: str) -> Dict:
    
    CHAPTER_RE = re.compile(r"^CHAPTER\s+(\d+)", re.IGNORECASE)
    SECTION_RE = re.compile(r"^(\d+\.\d+)\s+[A-Z\s]+$")  # e.g., "1.1 CHEMICAL EQUATIONS"

    document = {
        "document_title": doc_name,
        "chapters": []
    }

    current_chapter = None
    current_section = None
    
    content_buffer = [] 
    intro_buffer = []  # NEW: Buffer to collect content before first section
    in_intro = True    # NEW: Flag to track if we're still in intro

    def flush_buffer_to_section():
        nonlocal content_buffer, current_section
        if not content_buffer: return
        
        # Merge text paragraphs in buffer
        final_content = []
        text_stack = []
        
        for item in content_buffer:
            if item["type"] == "paragraph":
                text_stack.append(item["text"])
            else:
                # Flush text stack if element interrupt
                if text_stack:
                    merged = merge_paragraphs(text_stack)
                    for m in merged: final_content.append({"type": "paragraph", "text": m})
                    text_stack = []
                final_content.append(item)
        
        # Flush remaining text
        if text_stack:
            merged = merge_paragraphs(text_stack)
            for m in merged: final_content.append({"type": "paragraph", "text": m})

        if current_section:
            current_section["content"].extend(final_content)
        content_buffer = []

    # 1. Flatten all pages into a single stream
    stream = []
    for p in pages_data:
        stream.extend(p["content"])

    # 2. Process stream
    for item in stream:
        if item["type"] == "paragraph":
            text = clean_text(item["text"])
            if not text: continue

            # Check for Chapter Heading
            ch_match = CHAPTER_RE.match(text)
            if ch_match:
                # Flush intro if exists
                if in_intro and intro_buffer:
                    flush_buffer_to_section()
                    in_intro = False
                else:
                    flush_buffer_to_section()
                
                # Create new chapter
                current_chapter = {
                    "chapter_id": ch_match.group(1),
                    "title": text,
                    "sections": []
                }
                document["chapters"].append(current_chapter)
                
                # Don't create default intro section here anymore
                current_section = None
                continue

            # Check for Section Heading
            sec_match = SECTION_RE.match(text)
            if sec_match:
                # If this is first section and we have intro content, flush it
                if in_intro and intro_buffer:
                    # Ensure we have a chapter (Fallback)
                    if not current_chapter:
                        current_chapter = {
                            "chapter_id": "1",
                            "title": doc_name,
                            "sections": []
                        }
                        document["chapters"].append(current_chapter)
                    
                    # Create Introduction section with buffered content
                    intro_section = {"section_title": "Introduction", "content": []}
                    current_chapter["sections"].append(intro_section)
                    current_section = intro_section
                    
                    # Flush intro_buffer into it
                    content_buffer = intro_buffer.copy()
                    intro_buffer = []
                    flush_buffer_to_section()
                    in_intro = False
                else:
                    flush_buffer_to_section()
                
                # Ensure we have a chapter (Fallback)
                if not current_chapter:
                    current_chapter = {
                        "chapter_id": "1",
                        "title": doc_name,
                        "sections": []
                    }
                    document["chapters"].append(current_chapter)

                # Start new section
                current_section = {
                    "section_title": text,
                    "content": []
                }
                current_chapter["sections"].append(current_section)
                continue

            # Normal text - collect in intro_buffer if still in intro phase
            if in_intro:
                intro_buffer.append(item)
            else:
                content_buffer.append(item)

        else:
            # Element reference
            if in_intro:
                intro_buffer.append(item)
            else:
                content_buffer.append(item)

    # Final flush
    if in_intro and intro_buffer:
        # Entire document had no sections, wrap in default chapter + intro
        if not current_chapter:
            current_chapter = {
                "chapter_id": "1",
                "title": doc_name,
                "sections": []
            }
            document["chapters"].append(current_chapter)
        
        intro_section = {"section_title": "Introduction", "content": []}
        current_chapter["sections"].append(intro_section)
        current_section = intro_section
        content_buffer = intro_buffer
    
    flush_buffer_to_section()
    
    # Fallback: If no chapters detected at all, wrap everything
    if not document["chapters"] and current_section and current_section["content"]:
         document["chapters"] = [{
             "chapter_id": "1",
             "title": doc_name,
             "sections": [current_section]
         }]

    return document


# ================================================================
# 5. MAIN
# ================================================================

if __name__ == "__main__":
    PDF_PATH = "data/raw/Chemical Reactions.pdf"
    MODEL_PATH = "best.pt" 
    OUTPUT_DIR = "data/processed"
    
    doc_name = os.path.splitext(os.path.basename(PDF_PATH))[0]

    print(">>> Running YOLO Segmentation...")
    detections = run_yolo_segmentation(PDF_PATH, MODEL_PATH)
    
    print(">>> Extracting Text & Merging...")
    pages_data = extract_text_with_flags(PDF_PATH, detections)
    
    print(">>> Structuring JSON...")
    final_json = structure_document(pages_data, doc_name)
    
    out_path = os.path.join(OUTPUT_DIR, "final_output.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_json, f, ensure_ascii=False, indent=2)
        
    print(f"Done! Saved to {out_path}")