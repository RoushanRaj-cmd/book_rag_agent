"""PDF text extraction with YOLO segmentation mask filtering."""

from typing import Dict, List

from src.extraction.yolo_segmentation import boxes_overlap, point_inside_mask


def group_by_page(detections: List[Dict]) -> Dict[int, List[Dict]]:
    by_page: Dict[int, List[Dict]] = {}
    for det in detections:
        by_page.setdefault(det["page"], []).append(det)
    return by_page


def is_text_inside_detection(span_bbox: tuple, detections: List[Dict]) -> bool:
    for det in detections:
        if boxes_overlap(span_bbox, det["bbox_pdf"]):
            if point_inside_mask(span_bbox, det["mask_pixel"], det["zoom"]):
                return True
    return False


def merge_bboxes(a: tuple, b: tuple) -> tuple:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def extract_page_text(page, detections: List[Dict]) -> List[Dict]:
    content: List[Dict] = []
    for block in page.get_text("dict").get("blocks", []):
        if block["type"] != 0:
            continue
        for line in block.get("lines", []):
            texts, bbox = [], None
            for span in line.get("spans", []):
                text, span_bbox = span.get("text", "").strip(), span.get("bbox")
                if text and not is_text_inside_detection(span_bbox, detections):
                    texts.append(text)
                    bbox = span_bbox if bbox is None else merge_bboxes(bbox, span_bbox)
            if texts:
                content.append(
                    {"type": "paragraph", "text": " ".join(texts), "y": bbox[1] if bbox else 0}
                )
    return content


def create_element_refs(detections: List[Dict]) -> List[Dict]:
    return [
        {
            "type": "element_ref",
            "element_type": d["type"],
            "element_id": d["element_id"],
            "path": d["path"],
            "y": d["bbox_pdf"][1],
        }
        for d in detections
    ]


def extract_text_from_pdf(pdf_path: str, detections: List[Dict]) -> List[Dict]:
    import fitz

    pdf = fitz.open(pdf_path)
    by_page = group_by_page(detections)
    pages = []

    try:
        for idx, page in enumerate(pdf):
            page_dets = by_page.get(idx, [])
            items = extract_page_text(page, page_dets) + create_element_refs(page_dets)
            items.sort(key=lambda item: item["y"])
            pages.append({"page": idx + 1, "content": items})
    finally:
        pdf.close()

    return pages
