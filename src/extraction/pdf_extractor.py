"""PDF text extraction with YOLO mask-based filtering."""
import fitz
from typing import List, Dict

from src.extraction.yolo_segmentation import point_inside_mask, boxes_overlap


def group_by_page(detections: List[Dict]) -> Dict[int, List[Dict]]:
    """Group detections by their page number."""
    by_page = {}
    for det in detections:
        page = det["page"]
        by_page.setdefault(page, []).append(det)
    return by_page


def is_text_inside_detection(span_bbox: tuple, detections: List[Dict]) -> bool:
    """Check if a text span's center falls inside any detection mask."""
    for det in detections:
        if boxes_overlap(span_bbox, det["bbox_pdf"]):
            if point_inside_mask(span_bbox, det["mask_pixel"], det["zoom"]):
                return True
    return False


def merge_bounding_boxes(box_a: tuple, box_b: tuple) -> tuple:
    """Merge two bounding boxes into one that contains both."""
    return (
        min(box_a[0], box_b[0]),
        min(box_a[1], box_b[1]),
        max(box_a[2], box_b[2]),
        max(box_a[3], box_b[3])
    )


def extract_page_text(page, detections: List[Dict]) -> List[Dict]:
    """Extract text content from a page, excluding text inside detected graphics."""
    text_dict = page.get_text("dict")
    content = []

    for block in text_dict.get("blocks", []):
        if block["type"] != 0:  # Skip non-text blocks
            continue

        for line in block.get("lines", []):
            line_texts = []
            line_bbox = None

            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                bbox = span.get("bbox")
                
                if not text:
                    continue

                if not is_text_inside_detection(bbox, detections):
                    line_texts.append(text)
                    line_bbox = bbox if line_bbox is None else merge_bounding_boxes(line_bbox, bbox)

            if line_texts:
                content.append({
                    "type": "paragraph",
                    "text": " ".join(line_texts),
                    "y": line_bbox[1] if line_bbox else 0
                })

    return content


def create_element_references(detections: List[Dict]) -> List[Dict]:
    """Create element reference items from detections."""
    return [{
        "type": "element_ref",
        "element_type": det["type"],
        "element_id": det["element_id"],
        "path": det["path"],
        "y": det["bbox_pdf"][1]
    } for det in detections]


def sort_and_clean_content(content: List[Dict]) -> List[Dict]:
    """Sort content by vertical position and remove temporary y coordinate."""
    content.sort(key=lambda item: item["y"])
    for item in content:
        item.pop("y", None)
    return content


def extract_text_from_pdf(pdf_path: str, detections: List[Dict]) -> List[Dict]:
    """
    Extract text from PDF pages, filtering out text that overlaps with detected graphics.
    
    Returns list of page data with paragraphs and element references sorted by position.
    """
    pdf = fitz.open(pdf_path)
    detections_by_page = group_by_page(detections)
    pages = []

    for page_index, page in enumerate(pdf):
        page_detections = detections_by_page.get(page_index, [])
        
        text_content = extract_page_text(page, page_detections)
        element_refs = create_element_references(page_detections)
        
        all_content = sort_and_clean_content(text_content + element_refs)
        
        pages.append({
            "page": page_index + 1,
            "content": all_content
        })

    return pages
