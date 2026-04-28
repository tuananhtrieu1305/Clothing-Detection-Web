"""
api.py — FastAPI routes cho Chặng 1: Object Detection
Thành viên 2 (ResNet50) và Thành viên 3 (Node.js) gọi vào đây.

Chạy local:
    uv run uvicorn api:app --host 0.0.0.0 --port 8001 --reload

Chạy qua Docker:
    docker compose up object-detection

Swagger UI: http://localhost:8001/docs
"""

import base64
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from detector import ClothingDetector
from schemas import Base64Request, DetectionResponse
from utils import crops_to_response

# ============================================================
# Khởi tạo app và detector (load model 1 lần duy nhất)
# ============================================================
app      = FastAPI(title="Clothing Detection API", version="1.0.0")
detector = ClothingDetector(model_path='weights/best.pt', conf=0.5)

# Cho phép Node.js / React frontend gọi API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Endpoints
# ============================================================

@app.get("/health")
def health_check():
    """Kiểm tra server đang chạy."""
    return {"status": "ok", "model": "YOLOv8m DeepFashion2"}


@app.post("/detect/upload", response_model=DetectionResponse)
async def detect_from_upload(file: UploadFile = File(...)):
    """
    Endpoint 1: Nhận file ảnh upload từ frontend/Node.js.

    Dùng khi: người dùng upload ảnh qua web form (multipart/form-data).

    Ví dụ gọi từ Node.js:
        const formData = new FormData();
        formData.append('file', imageBuffer, 'image.jpg');
        const res = await axios.post('http://localhost:8001/detect/upload', formData);

    Ví dụ gọi từ Python (Thành viên 2):
        with open('test.jpg', 'rb') as f:
            res = requests.post('http://localhost:8001/detect/upload',
                                files={'file': f})
    """
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File phải là ảnh (jpg/png/...)")

    image_bytes = await file.read()

    try:
        crops = detector.detect_from_bytes(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if not crops:
        return DetectionResponse(
            success     = False,
            total_crops = 0,
            crops       = [],
            message     = "Không tìm thấy trang phục trong ảnh",
        )

    return crops_to_response(crops)


@app.post("/detect/base64", response_model=DetectionResponse)
async def detect_from_base64(request: Base64Request):
    """
    Endpoint 2: Nhận ảnh dạng base64 string (JSON body).

    Dùng khi: frontend gửi ảnh encode base64 qua JSON (application/json).

    Ví dụ gọi từ Node.js:
        const imageBase64 = fs.readFileSync('image.jpg', {encoding: 'base64'});
        const res = await axios.post('http://localhost:8001/detect/base64', {
            image_base64: imageBase64
        });

    Ví dụ gọi từ Python (Thành viên 2):
        import base64
        with open('test.jpg', 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
        res = requests.post('http://localhost:8001/detect/base64',
                            json={'image_base64': b64})
    """
    try:
        image_bytes = base64.b64decode(request.image_base64)
        crops       = detector.detect_from_bytes(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Lỗi decode ảnh: {str(e)}")

    if not crops:
        return DetectionResponse(
            success     = False,
            total_crops = 0,
            crops       = [],
            message     = "Không tìm thấy trang phục trong ảnh",
        )

    return crops_to_response(crops)