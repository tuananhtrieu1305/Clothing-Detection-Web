"""
schemas.py — Pydantic schemas cho Object Detection API
Định nghĩa cấu trúc dữ liệu request/response.
"""

from pydantic import BaseModel
from typing import Optional


class CropResult(BaseModel):
    class_id:       int
    class_name:     str            # Tên class tiếng Anh
    class_name_vi:  str            # Tên class tiếng Việt
    confidence:     float          # Độ tự tin (0.0 - 1.0)
    bbox:           list[int]      # [x1, y1, x2, y2] — tọa độ pixel gốc
    image_base64:   str            # Ảnh crop 224x224 encode base64


class DetectionResponse(BaseModel):
    success:     bool
    total_crops: int
    crops:       list[CropResult]
    message:     Optional[str] = None


class Base64Request(BaseModel):
    image_base64: str              # Ảnh gốc encode base64
