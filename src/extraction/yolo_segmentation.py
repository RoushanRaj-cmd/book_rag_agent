"""YOLO segmentation for PDF graphical element extraction."""
import cv2
import fitz
import numpy as np
from typing import List, Dict
from pathlib import Path
from ultralytics import YOLO

from src.config import (
    TEMP_DIR,
    EXTRACTED_DIR,
    DATA_DIR,
    PDF_RENDER_ZOOM,
    YOLO_CONFIDENCE,
    YOLO_CLASS_FOLDERS,
)


def point_inside_mask(bbox: tuple, mask: np.ndarray, zoom: float) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = int((x0 + x1) / 2 * zoom), int((y0 + y1) / 2 * zoom)
    h, w = mask.shape
    return mask[cy, cx] if 0 <= cx < w and 0 <= cy < h else False


def boxes_overlap(a: tuple, b: tuple) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def normalize_mask(mask: np.ndarray, size: tuple) -> np.ndarray:
    if mask.dtype != np.uint8:
        mask = (mask.astype(np.uint8) * 255)
    h, w = size
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def create_rgba_crop(image: np.ndarray, mask: np.ndarray, bounds: tuple) -> np.ndarray:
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

    output_dir = Path(output_dir) if output_dir else EXTRACTED_DIR
    confidence = confidence or YOLO_CONFIDENCE
    zoom = zoom or PDF_RENDER_ZOOM

    # Ensure output folders exist
    for folder in YOLO_CLASS_FOLDERS.values():
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    pdf = fitz.open(pdf_path)
    model = YOLO(model_path)
    detections: List[Dict] = []

    for page_idx, page in enumerate(pdf):
        img_path = TEMP_DIR / f"page_{page_idx}.png"
        page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(str(img_path))

        results = model.predict(
            source=str(img_path),
            conf=confidence,
            verbose=False
        )[0]

        image = cv2.imread(str(img_path))
        if image is None or results.boxes is None:
            continue

        h, w = image.shape[:2]
        boxes = results.boxes.xyxy.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy()
        masks = (
            results.masks.data.cpu().numpy()
            if hasattr(results, "masks") and results.masks
            else None
        )

        for idx, box in enumerate(boxes):
            if masks is None or idx >= masks.shape[0]:
                continue

            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
            x2, y2 = min(w, int(box[2])), min(h, int(box[3]))

            if image[y1:y2, x1:x2].size == 0:
                continue

            class_name = model.names[int(class_ids[idx])]
            mask = normalize_mask(masks[idx], (h, w))
            rgba = create_rgba_crop(image, mask, (x1, y1, x2, y2))

            folder = YOLO_CLASS_FOLDERS.get(class_name, "images")
            element_id = f"p{page_idx + 1}_{class_name}_{idx}"

            asset_path = output_dir / folder / f"{element_id}.png"
            cv2.imwrite(str(asset_path), rgba)

            detections.append({
                "page": page_idx,
                "type": class_name,
                "bbox_pdf": [
                    x1 / zoom,
                    y1 / zoom,
                    x2 / zoom,
                    y2 / zoom
                ],
                "mask_pixel": mask > 0,
                "zoom": zoom,
                "path": asset_path.relative_to(DATA_DIR).as_posix(),
                "element_id": element_id
            })

    return detections
