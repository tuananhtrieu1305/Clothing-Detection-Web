FROM python:3.12-slim

# 1. Tải uv siêu tốc trực tiếp từ image chính thức của Astral
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 2. Copy 2 file quản lý thư viện của uv vào trước (giống hệt package.json)
COPY pyproject.toml uv.lock ./

# 3. Cài đặt dependencies
# --frozen: Bắt buộc dùng đúng phiên bản trong uv.lock (giống npm ci)
# --no-cache: Không lưu rác tải về để giảm dung lượng image
RUN uv sync --frozen --no-cache

# 4. Copy toàn bộ source code dự án vào
COPY . .

EXPOSE 8001

# 5. Dùng `uv run` để chạy uvicorn (nó sẽ tự động tìm vào .venv bên trong container)
# (Đổi main:app thành app.main:app nếu file main.py của bạn nằm trong thư mục con /app)
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]