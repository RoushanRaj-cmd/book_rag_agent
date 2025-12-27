"""YOLO segmentation for extracting graphical elements from PDF pages."""
import os
import cv2
import fitz
import numpy as np
from typing import List, Dict
from ultralytics import YOLO

from src.config import TEMP_DIR, EXTRACTED_DIR, PDF_RENDER_ZOOM, YOLO_CONFIDENCE, YOLO_CLASS_FOLDERS


def point_inside_mask(bbox: tuple, mask: np.ndarray, zoom: float) -> bool:
    """Check if the center point of a bounding box falls inside a mask."""
    x0, y0, x1, y1 = bbox
    center_x = int((x0 + x1) / 2 * zoom)
    center_y = int((y0 + y1) / 2 * zoom)
    
    height, width = mask.shape
    if 0 <= center_x < width and 0 <= center_y < height:
        return mask[center_y, center_x]
    return False


def boxes_overlap(box_a: tuple, box_b: tuple) -> bool:
    """Check if two bounding boxes have any overlap."""
    return not (box_a[2] < box_b[0] or box_a[0] > box_b[2] or
                box_a[3] < box_b[1] or box_a[1] > box_b[3])


def normalize_mask(mask: np.ndarray, target_size: tuple) -> np.ndarray:
    """Normalize mask to uint8 and resize to target dimensions."""
    if mask.dtype != np.uint8:
        mask = (mask.astype(np.uint8) * 255)
    
    height, width = target_size
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask


def create_rgba_crop(image: np.ndarray, mask: np.ndarray, bounds: tuple) -> np.ndarray:
    """Create an RGBA image crop with mask as alpha channel."""
    x1, y1, x2, y2 = bounds
    crop = image[y1:y2, x1:x2]
    alpha = mask[y1:y2, x1:x2]
    
    if alpha.max() <= 1:
        alpha = (alpha * 255).astype(np.uint8)
    
    b, g, r = cv2.split(crop)
    return cv2.merge([b, g, r, alpha])


def extract_yolo_detections(
    pdf_path: str,
    model_path: str,
    output_dir: str = None,
    confidence: float = None,
    zoom: float = None
) -> List[Dict]:
    """
    Run YOLO segmentation on PDF pages and extract detected graphical elements.
    
    Returns list of detections with page number, type, bounding box, mask, and asset path.
    """
    output_dir = output_dir or str(EXTRACTED_DIR)
    confidence = confidence or YOLO_CONFIDENCE
    zoom = zoom or PDF_RENDER_ZOOM
    
    for folder in YOLO_CLASS_FOLDERS.values():
        os.makedirs(f"{output_dir}/{folder}", exist_ok=True)

    pdf = fitz.open(pdf_path)
    model = YOLO(model_path)
    detections = []

    for page_index, page in enumerate(pdf):
        page_image_path = str(TEMP_DIR / f"page_{page_index}.png")
        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        pixmap.save(page_image_path)

        results = model.predict(source=page_image_path, conf=confidence, verbose=False)[0]
        image = cv2.imread(page_image_path)
        
        if image is None:
            continue
            
        img_height, img_width = image.shape[:2]
        
        if results.boxes is None:
            continue
            
        boxes = results.boxes.xyxy.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy()
        
        has_masks = hasattr(results, "masks") and results.masks is not None
        masks = results.masks.data.cpu().numpy() if has_masks else None

        for idx, box in enumerate(boxes):
            if masks is None or idx >= masks.shape[0]:
                continue

            x1, y1, x2, y2 = map(int, box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_width, x2), min(img_height, y2)

            class_name = model.names[int(class_ids[idx])]
            mask = normalize_mask(masks[idx], (img_height, img_width))

            crop = image[y1:y2, x1:x2]
            mask_crop = mask[y1:y2, x1:x2]
            
            if crop.size == 0 or mask_crop.size == 0:
                continue

            rgba = create_rgba_crop(image, mask, (x1, y1, x2, y2))
            
            folder = YOLO_CLASS_FOLDERS.get(class_name, "images")
            element_id = f"p{page_index + 1}_{class_name}_{idx}"
            asset_path = f"{output_dir}/{folder}/{element_id}.png"
            cv2.imwrite(asset_path, rgba)

            detections.append({
                "page": page_index,
                "type": class_name,
                "bbox_pdf": [x1/zoom, y1/zoom, x2/zoom, y2/zoom],
                "mask_pixel": mask > 0,
                "zoom": zoom,
                "path": asset_path,
                "element_id": element_id
            })

    return detections
