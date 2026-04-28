"""
utils.py — Hàm tiện ích cho Object Detection API
Chuyển đổi kết quả từ detector sang HTTP response.
"""

import cv2
import base64
import numpy as np

from schemas import CropResult, DetectionResponse


def ndarray_to_base64(img: np.ndarray) -> str:
    """Chuyển numpy array ảnh BGR thành base64 string (JPEG)."""
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')


def crops_to_response(crops: list[dict]) -> DetectionResponse:
    """
    Chuyển danh sách crops từ ClothingDetector thành DetectionResponse.

    Args:
        crops: Output của detector.detect_from_*() — list[dict] với các key:
               image, class_id, class_name, class_name_vi, confidence, bbox

    Returns:
        DetectionResponse với success=True và danh sách CropResult.
    """
    results = []
    for c in crops:
        results.append(CropResult(
            class_id      = c['class_id'],
            class_name    = c['class_name'],
            class_name_vi = c['class_name_vi'],
            confidence    = c['confidence'],
            bbox          = c['bbox'],
            image_base64  = ndarray_to_base64(c['image']),
        ))
    return DetectionResponse(
        success     = True,
        total_crops = len(results),
        crops       = results,
    )
