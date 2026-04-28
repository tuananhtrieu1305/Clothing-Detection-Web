# 🎯 Object Detection Service — Chặng 1

**Vai trò trong pipeline:** Nhận ảnh người mặc quần áo → Phát hiện và cắt ra từng món đồ → Trả về ảnh crop 224×224 kèm metadata cho Chặng 2 (Feature Extraction).

```
Ảnh gốc  ──►  YOLOv8m  ──►  Crop 224×224  ──►  base64 JSON  ──►  Chặng 2 / Node.js
```

---

## 📁 Cấu trúc file

```
object-detection/
├── api.py          # FastAPI routes (2 endpoint: /detect/upload, /detect/base64)
├── schemas.py      # Pydantic models: CropResult, DetectionResponse, Base64Request
├── utils.py        # Hàm tiện ích: ndarray_to_base64, crops_to_response
├── detector.py     # Logic thuần YOLOv8 — Thành viên 2 có thể import trực tiếp
├── predict.py      # Script test/demo nhanh ở local (không dùng trong Docker)
├── main.py         # Script training (chỉ tham khảo, không dùng trong pipeline)
├── weights/
│   └── best.pt     # Model đã train (YOLOv8m, 10 class quần áo)
└── Dockerfile
```

---

## 🏷️ Các class được nhận diện

| ID | Tên tiếng Anh | Tên tiếng Việt |
|---|---|---|
| 0 | short_sleeve_top | Áo tay ngắn |
| 1 | long_sleeve_top | Áo tay dài |
| 2 | long_sleeve_outwear | Áo khoác tay dài |
| 3 | vest | Áo vest |
| 4 | shorts | Quần short |
| 5 | trousers | Quần dài |
| 6 | skirt | Váy ngắn |
| 7 | short_sleeve_dress | Váy tay ngắn |
| 8 | long_sleeve_dress | Váy tay dài |
| 9 | vest_dress | Váy vest |

---

## 🚀 Chạy service

### Chạy toàn bộ dự án (khuyến nghị)

```bash
# Từ thư mục gốc Clothing-Detection-Web/
docker compose up --build
```

Object Detection sẽ chạy tại: **`http://localhost:8001`**

### Chạy riêng để phát triển/test

```bash
cd object-detection/

# Cài thư viện (dùng uv)
uv sync

# Khởi động server
uv run uvicorn api:app --host 0.0.0.0 --port 8001 --reload
```

---

## 📡 API Reference

### `GET /health`

Kiểm tra service đang sống.

**Response:**
```json
{
  "status": "ok",
  "model": "YOLOv8m DeepFashion2"
}
```

---

### `POST /detect/upload`

Nhận file ảnh upload dạng `multipart/form-data`, trả về danh sách các món đồ nhận diện được.

**Request:** `Content-Type: multipart/form-data`

| Field | Type | Mô tả |
|---|---|---|
| `file` | file | File ảnh (jpg, png, webp...) |

**Response thành công (`success: true`):**
```json
{
  "success": true,
  "total_crops": 2,
  "crops": [
    {
      "class_id": 1,
      "class_name": "long_sleeve_top",
      "class_name_vi": "Áo tay dài",
      "confidence": 0.9123,
      "bbox": [45, 30, 280, 350],
      "image_base64": "/9j/4AAQSkZJRgABAQ..."
    },
    {
      "class_id": 5,
      "class_name": "trousers",
      "class_name_vi": "Quần dài",
      "confidence": 0.8754,
      "bbox": [60, 340, 260, 620],
      "image_base64": "/9j/4AAQSkZJRgABAQ..."
    }
  ],
  "message": null
}
```

**Response không tìm thấy trang phục (`success: false`):**
```json
{
  "success": false,
  "total_crops": 0,
  "crops": [],
  "message": "Không tìm thấy trang phục trong ảnh"
}
```

---

### `POST /detect/base64`

Nhận ảnh dạng base64 string qua JSON body.

**Request:** `Content-Type: application/json`

```json
{
  "image_base64": "/9j/4AAQSkZJRgABAQAAAQABAAD..."
}
```

**Response:** Cùng format với `/detect/upload`.

---

## 🔗 Hướng dẫn tích hợp — Thành viên 2 (Python / ResNet50)

Bạn có **2 cách** để lấy ảnh crop từ Chặng 1:

### Cách 1: Gọi qua HTTP API (khi chạy song song bằng Docker)

```python
import requests
import base64
import numpy as np
import cv2

def get_crops_from_api(image_path: str) -> list[dict]:
    """
    Gọi API Object Detection, trả về list ảnh crop numpy array.
    Dùng khi cả 2 service đều chạy trong Docker.
    """
    DETECTION_URL = "http://object-detection:8001"  # hostname trong Docker network
    # Hoặc dùng http://localhost:8001 nếu chạy local

    with open(image_path, 'rb') as f:
        response = requests.post(
            f"{DETECTION_URL}/detect/upload",
            files={'file': f},
            timeout=30,
        )

    response.raise_for_status()
    data = response.json()

    if not data['success']:
        print(f"Không có trang phục: {data['message']}")
        return []

    crops = []
    for item in data['crops']:
        # Giải mã base64 → numpy array (224, 224, 3) BGR
        img_bytes = base64.b64decode(item['image_base64'])
        nparr     = np.frombuffer(img_bytes, np.uint8)
        img_bgr   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        crops.append({
            'image':         img_bgr,          # numpy (224, 224, 3) BGR
            'class_id':      item['class_id'],
            'class_name':    item['class_name'],
            'class_name_vi': item['class_name_vi'],
            'confidence':    item['confidence'],
            'bbox':          item['bbox'],
        })

    return crops


# Ví dụ dùng:
crops = get_crops_from_api('test.jpg')
for crop in crops:
    print(f"[{crop['class_name_vi']}] conf={crop['confidence']:.0%}")
    img = crop['image']  # Đưa thẳng vào ResNet50 pipeline của bạn
```

### Cách 2: Import trực tiếp `ClothingDetector` (không qua HTTP, nếu tích hợp cùng process)

```python
import sys
sys.path.append('../object-detection')  # Chỉnh đường dẫn cho phù hợp

from detector import ClothingDetector

detector = ClothingDetector(model_path='../object-detection/weights/best.pt', conf=0.5)

# Từ file ảnh
crops = detector.detect_from_path('test.jpg')

# Từ bytes (ví dụ từ HTTP upload)
with open('test.jpg', 'rb') as f:
    crops = detector.detect_from_bytes(f.read())

# Mỗi phần tử trong crops:
# {
#   'image':         numpy (224, 224, 3) BGR  ← đưa vào ResNet50
#   'class_id':      int
#   'class_name':    str   (tiếng Anh)
#   'class_name_vi': str   (tiếng Việt)
#   'confidence':    float
#   'bbox':          [x1, y1, x2, y2]
# }
for crop in crops:
    img = crop['image']  # numpy array 224x224x3 BGR — đưa thẳng vào model
```

> **Lưu ý quan trọng:** Ảnh crop trả về định dạng **BGR** (OpenCV mặc định).
> Trước khi đưa vào ResNet50 (PyTorch/torchvision), cần chuyển sang **RGB** và normalize:
> ```python
> from torchvision import transforms
> transform = transforms.Compose([
>     transforms.ToPILImage(),
>     transforms.Resize((224, 224)),         # Đã 224x224 rồi nhưng để đảm bảo
>     transforms.ToTensor(),
>     transforms.Normalize(mean=[0.485, 0.456, 0.406],
>                          std=[0.229, 0.224, 0.225]),
> ])
> # img là numpy BGR từ detector
> img_rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
> img_tensor = transform(img_rgb).unsqueeze(0)  # shape: (1, 3, 224, 224)
> ```

---

## 🔗 Hướng dẫn tích hợp — Thành viên 3 (Node.js / Express)

### Luồng hoàn chỉnh từ phía Node.js

```
User upload ảnh → Node.js nhận → Gọi /detect/upload → Nhận JSON crops
→ Lấy image_base64 của từng crop → Gọi Feature Extraction Service
→ Nhận Top 5 ID từ Faiss → Query MongoDB → Trả về kết quả cho Frontend
```

### Ví dụ: Xử lý upload ảnh và gọi Detection API

```javascript
// routes/detect.js
const axios    = require('axios');
const FormData = require('form-data');

const DETECTION_URL = process.env.DETECTION_API_URL || 'http://object-detection:8001';
const FEATURE_URL   = process.env.FEATURE_API_URL   || 'http://feature-extraction:8000';

/**
 * POST /api/search
 * Nhận file ảnh từ frontend, chạy toàn bộ pipeline, trả về top sản phẩm.
 */
async function searchByImage(req, res) {
  try {
    // --- Bước 1: Gọi Object Detection ---
    const formData = new FormData();
    formData.append('file', req.file.buffer, {
      filename:    req.file.originalname,
      contentType: req.file.mimetype,
    });

    const detectionRes = await axios.post(
      `${DETECTION_URL}/detect/upload`,
      formData,
      { headers: formData.getHeaders(), timeout: 30000 },
    );

    const { success, crops, message } = detectionRes.data;

    if (!success || crops.length === 0) {
      return res.status(400).json({ error: message || 'Không tìm thấy trang phục' });
    }

    // --- Bước 2: Với mỗi crop, gọi Feature Extraction ---
    // (Thành viên 2 sẽ cung cấp endpoint này)
    const results = [];
    for (const crop of crops) {
      const featureRes = await axios.post(
        `${FEATURE_URL}/extract`,   // endpoint của Thành viên 2
        { image_base64: crop.image_base64 },
        { timeout: 30000 },
      );

      // featureRes.data.top5_ids là danh sách ID từ Faiss
      const top5Ids = featureRes.data.top5_ids;

      // --- Bước 3: Query MongoDB lấy thông tin sản phẩm ---
      const products = await Product.find({ _id: { $in: top5Ids } });

      results.push({
        detected_class:    crop.class_name_vi,
        confidence:        crop.confidence,
        similar_products:  products,
      });
    }

    return res.json({ success: true, results });

  } catch (err) {
    console.error('Pipeline error:', err.message);
    return res.status(500).json({ error: 'Lỗi hệ thống' });
  }
}

module.exports = { searchByImage };
```

### Kiểm tra API nhanh bằng curl

```bash
# Health check
curl http://localhost:8001/health

# Upload file ảnh
curl -X POST http://localhost:8001/detect/upload \
     -F "file=@/path/to/image.jpg"

# Gửi base64 qua JSON
IMAGE_B64=$(base64 -w 0 /path/to/image.jpg)
curl -X POST http://localhost:8001/detect/base64 \
     -H "Content-Type: application/json" \
     -d "{\"image_base64\": \"$IMAGE_B64\"}"
```

---

## ⚙️ Chi tiết kỹ thuật

| Tham số | Giá trị | Giải thích |
|---|---|---|
| Model | YOLOv8m | Medium — cân bằng tốc độ và accuracy |
| Confidence threshold | ≥ 0.5 | Lọc bỏ nhận diện kém chắc chắn |
| Padding | 10 px | Mở rộng bounding box để lấy viền áo/quần |
| Size filter | ≥ 50×50 px | Loại bỏ crop quá nhỏ/mờ |
| Output size | 224×224 px | Chuẩn đầu vào cho ResNet50 ở Chặng 2 |
| Output format | BGR numpy / base64 JPEG | Numpy khi import trực tiếp, base64 qua HTTP |

---

## 🐛 Test / Demo nhanh (không cần Docker)

```bash
cd object-detection/
uv run python predict.py
# Kết quả lưu tại cropped_items/ — bao gồm ảnh annotated và từng crop
```

Chỉnh `image_path` trong `predict.py` để test với ảnh tùy ý.

---

## 🌐 Swagger UI

Khi server đang chạy, truy cập **http://localhost:8001/docs** để test API trực tiếp trên trình duyệt.
