from ultralytics import YOLO

def train_clothing_model():
    """
    Script train YOLOv8m trên DeepFashion2 dataset (10 class quần áo).
    Đã train thực tế trên Lightning AI với A100 GPU.
    File này dùng để tham khảo lại cấu hình đã dùng.
    """
    print("Khởi tạo YOLOv8 Medium...")
    model = YOLO('yolov8m.pt')   # Medium — cân bằng tốt giữa tốc độ và accuracy

    print("Bắt đầu training...")
    results = model.train(
        # Dataset
        data    = './datasets/data.yaml',
        epochs  = 80,
        imgsz   = 640,

        # Hardware — train trên Lightning AI A100
        device  = 0,
        batch   = 16,
        workers = 4,

        # Augmentation — quan trọng để nhận diện quần áo tối màu
        hsv_v       = 0.4,    # tăng variance độ sáng → fix quần áo màu đen
        hsv_s       = 0.7,
        hsv_h       = 0.015,
        mosaic      = 1.0,    # ghép 4 ảnh → đa dạng góc nhìn
        fliplr      = 0.5,
        mixup       = 0.1,

        # Optimizer
        optimizer    = 'AdamW',
        lr0          = 0.0005,
        weight_decay = 0.0005,

        # Lưu kết quả
        save_period = 5,
        project     = 'runs/detect',
        name        = 'deepfashion2_yolov8m',
    )

    print("Training hoàn tất!")
    print("best.pt tại: runs/detect/deepfashion2_yolov8m/weights/best.pt")

if __name__ == '__main__':
    train_clothing_model()