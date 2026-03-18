# 👕 Cothing Detection Web App (AI Fashion Search)

Dự án ứng dụng tìm kiếm thời trang bằng hình ảnh, sử dụng YOLOv8 (Object Detection), ResNet50 (Feature Extraction) và MERN Stack. Toàn bộ hệ thống được đóng gói và chạy trơn tru trên Docker.

## 🏗 Cấu trúc dự án

- `/feature-extraction`: AI Service trích xuất đặc trưng ảnh (Python/FastAPI) - Port 8000
- `/object-detection`: AI Service nhận diện vùng quần áo (Python/FastAPI) - Port 8001
- `/web/be`: Backend xử lý logic và Database (Node.js/Express) - Port 5000
- `/web/fe`: Frontend giao diện người dùng (React/Vite) - Port 5173
- `mongodb`: Database lưu trữ dữ liệu sản phẩm - Port 27017

---

## 🚀 Hướng dẫn khởi chạy lần đầu (Cho thành viên mới)

**Bước 0: Cài đặt công cụ `uv` (Bắt buộc cho team Python)**
Dự án sử dụng `uv` thay cho `pip` để quản lý gói Python với tốc độ cực nhanh. Bạn cần cài nó lên máy thật của mình:

- **Dành cho macOS / Linux / Ubuntu WSL:**
  ```bash
  curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
  ```
  (⚠️ Lưu ý: Nếu Ubuntu gợi ý lệnh `sudo snap install astral-uv`, TUYỆT ĐỐI KHÔNG DÙNG. Cài qua snap trên WSL sẽ gây ra hàng loạt lỗi phân quyền (Permission Denied) với Docker. Chỉ dùng lệnh `curl` ở trên!)
- Dành cho Windows (Chạy trong PowerShell):
  ```bash
  powershell -ExecutionPolicy ByPass -c "irm [https://astral.sh/uv/install.ps1](https://astral.sh/uv/install.ps1) | iex"
  ```
  (Sau khi cài xong, hãy khởi động lại terminal/VS Code để máy tính nhận lệnh `uv`)

**1. Clone dự án về máy**

```bash
git clone <link-repo-cua-nhom>
cd Clothing-Detection-Web
```

**2. Khởi động toàn bộ hệ thống**

Đảm bảo bạn đã cài Docker Desktop. Chạy lệnh sau ở thư mục gốc:

```bash
docker compose up --build
```

Lần đầu tiên sẽ mất khoảng vài phút để tải các Image (MongoDB, Python, Node) và tự động cài đặt các thư viện cần thiết.

---

## ⚠️ QUY TRÌNH CÀI ĐẶT THƯ VIỆN (RẤT QUAN TRỌNG)

Dự án này chia làm 2 môi trường riêng biệt (Python cho AI và Node.js cho Web). Hãy đọc kỹ quy tắc dưới đây để tránh làm hỏng môi trường của team!

**1. Dành cho Code AI (Thư mục feature-extraction & object-detection)**

**🚨 QUY TẮC SỐ 1:** KHÔNG DÙNG `pip`. CHÚNG TA SỬ DỤNG `uv` ĐỂ QUẢN LÝ GÓI SIÊU TỐC.

**🚨 QUY TẮC SỐ 2:** KHÔNG CHẠY `uv add` TRỰC TIẾP TRÊN MÁY THẬT.

Để tránh xung đột quyền sở hữu file (Permission denied) giữa Linux/Windows và Docker, mọi thao tác cài đặt thư viện Python phải được thực hiện thông qua Docker bằng lệnh `exec`.

Cú pháp chuẩn để cài thêm thư viện:

```bash
# Cài cho Object Detection:
docker compose exec object-detection uv add <tên_thư_viện>

# Cài cho Feature Extraction:
docker compose exec feature-extraction uv add <tên_thư_viện>
```

📌 Ví dụ: Muốn cài `numpy` cho Object Detection, bạn mở terminal ở thư mục gốc dự án và gõ:

```bash
docker compose exec object-detection uv add numpy.
```

**Điều gì sẽ xảy ra?**

Docker sẽ tự động tải thư viện vào môi trường ảo của nó, tự động cập nhật file `pyproject.toml` + `uv.lock`, và đồng bộ file đó ra ngoài máy cho bạn commit lên Git. Bạn có thể code tiếp ngay lập tức (Hot-reload) mà không cần restart Docker!

**2. Dành cho Code Web (Thư mục web/be & web/fe)**

Khác với Python, phần Web sử dụng Node.js quản lý qua `package.json`. Bạn CÓ THỂ CÀI ĐẶT BÌNH THƯỜNG trên máy thật của bạn.

1. Mở terminal đi vào thư mục tương ứng (VD: `cd web/be`).

2. Chạy lệnh cài đặt như bình thường:
   ```bash
   npm install <tên_thư_viện>
   ```
3. Khởi động lại Docker để nó nhận diện package mới

## 🎮 Kích hoạt sức mạnh GPU (Dành cho thành viên có card rời NVIDIA)

Nếu máy bạn có card NVIDIA và đã cài NVIDIA Container Toolkit, hãy tạo một file `docker-compose.override.yml` ở thư mục gốc với nội dung sau để Docker dùng GPU chạy model cho nhanh:

```bash
services:
  feature-extraction:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  object-detection:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```
