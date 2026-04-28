"""
detector.py — Chặng 1: Object Detection & Cropping
Đây là module logic thuần, không phụ thuộc Flask/FastAPI.
Thành viên 2 có thể import trực tiếp nếu cần.
"""
 
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
 
# ============================================================
# Class names — khớp với CATEGORY_MAP đã train
# ============================================================
CLASS_NAMES = {
    0: 'short_sleeve_top',
    1: 'long_sleeve_top',
    2: 'long_sleeve_outwear',
    3: 'vest',
    4: 'shorts',
    5: 'trousers',
    6: 'skirt',
    7: 'short_sleeve_dress',
    8: 'long_sleeve_dress',
    9: 'vest_dress',
}
 
CLASS_NAMES_VI = {
    0: 'Áo tay ngắn',
    1: 'Áo tay dài',
    2: 'Áo khoác tay dài',
    3: 'Áo vest',
    4: 'Quần short',
    5: 'Quần dài',
    6: 'Váy ngắn',
    7: 'Váy tay ngắn',
    8: 'Váy tay dài',
    9: 'Váy vest',
}
 
 
class ClothingDetector:
    """
    Detector quần áo dùng YOLOv8.
 
    Cách dùng (import trực tiếp):
        from detector import ClothingDetector
        detector = ClothingDetector('weights/best.pt')
        crops = detector.detect_from_path('test.jpg')
        crops = detector.detect_from_bytes(image_bytes)
    """
 
    def __init__(self, model_path: str = 'weights/best.pt', conf: float = 0.5, padding: int = 10):
        """
        Args:
            model_path: Đường dẫn tới file best.pt
            conf:       Ngưỡng confidence (0.0 - 1.0)
            padding:    Số pixel mở rộng bounding box
        """
        self.model   = YOLO(model_path)
        self.conf    = conf
        self.padding = padding
        print(f"✅ Loaded model: {model_path}")
 
    # ----------------------------------------------------------
    # Public API — 2 đầu vào được hỗ trợ
    # ----------------------------------------------------------
 
    def detect_from_path(self, image_path: str) -> list[dict]:
        """
        Nhận đường dẫn file ảnh, trả về danh sách crops.
 
        Args:
            image_path: Đường dẫn tới file ảnh
 
        Returns:
            List[dict] — mỗi dict gồm:
                - image:      numpy array (224, 224, 3) BGR
                - class_id:   int
                - class_name: str (tiếng Anh)
                - class_name_vi: str (tiếng Việt)
                - confidence: float
                - bbox:       [x1, y1, x2, y2] pixel gốc
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")
        return self._process(img)
 
    def detect_from_bytes(self, image_bytes: bytes) -> list[dict]:
        """
        Nhận bytes của file ảnh (từ HTTP upload), trả về danh sách crops.
 
        Args:
            image_bytes: Nội dung file ảnh dạng bytes
 
        Returns:
            List[dict] — cùng format với detect_from_path
        """
        nparr = np.frombuffer(image_bytes, np.uint8)
        img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Không thể decode ảnh từ bytes")
        return self._process(img)
 
    # ----------------------------------------------------------
    # Internal processing
    # ----------------------------------------------------------
 
    def _process(self, img: np.ndarray) -> list[dict]:
        """Xử lý ảnh numpy array, trả về crops."""
        h_img, w_img = img.shape[:2]
        results      = self.model.predict(img, conf=self.conf, verbose=False)
 
        crops = []
        for result in results:
            for box in result.boxes:
                cls_id   = int(box.cls[0])
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
 
                # Áp dụng padding
                x1p = max(0, x1 - self.padding)
                y1p = max(0, y1 - self.padding)
                x2p = min(w_img, x2 + self.padding)
                y2p = min(h_img, y2 + self.padding)
 
                # Lọc kích thước quá nhỏ
                if (x2p - x1p) < 50 or (y2p - y1p) < 50:
                    continue
 
                crop         = img[y1p:y2p, x1p:x2p]
                crop_resized = cv2.resize(crop, (224, 224))
 
                crops.append({
                    'image':         crop_resized,          # numpy (224,224,3) BGR
                    'class_id':      cls_id,
                    'class_name':    CLASS_NAMES.get(cls_id, f'class_{cls_id}'),
                    'class_name_vi': CLASS_NAMES_VI.get(cls_id, ''),
                    'confidence':    round(conf_val, 4),
                    'bbox':          [x1, y1, x2, y2],     # tọa độ gốc chưa pad
                })
 
        return crops