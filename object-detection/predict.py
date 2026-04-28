import cv2
import os
import numpy as np
from ultralytics import YOLO

def detect_and_crop(image_path, model_path, output_dir='cropped_items', conf=0.5):
    print(f"Đang phân tích ảnh: {image_path}...")

    model = YOLO(model_path)
    img   = cv2.imread(image_path)
    if img is None:
        print("Lỗi: Không tìm thấy ảnh hoặc đường dẫn sai!")
        return []

    h_img, w_img = img.shape[:2]
    results = model.predict(source=image_path, conf=conf, verbose=False)

    os.makedirs(output_dir, exist_ok=True)
    cropped_images = []

    # Màu cho từng class (BGR)
    COLORS = [
        (255, 87,  34), (33, 150, 243), (76, 175,  80),
        (156, 39, 176), (255, 193,  7), (0,  188, 212),
        (244, 67, 54),  (63, 81,  181), (0,  150, 136),
        (255, 152,  0),
    ]

    img_annotated = img.copy()

    for result in results:
        boxes = result.boxes
        for i, box in enumerate(boxes):
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf_val = float(box.conf[0])
            color    = COLORS[cls_id % len(COLORS)]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Vẽ bounding box lên ảnh gốc để visualize
            cv2.rectangle(img_annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {conf_val:.0%}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_annotated, (x1, y1-lh-8), (x1+lw+4, y1), color, -1)
            cv2.putText(img_annotated, label, (x1+2, y1-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # Padding & size filter
            pad = 10
            x1p = max(0, x1 - pad)
            y1p = max(0, y1 - pad)
            x2p = min(w_img, x2 + pad)
            y2p = min(h_img, y2 + pad)

            if (x2p - x1p) < 50 or (y2p - y1p) < 50:
                print(f"  ⏭️  Bỏ qua [{cls_name}] kích thước quá nhỏ")
                continue

            crop         = img[y1p:y2p, x1p:x2p]
            crop_resized = cv2.resize(crop, (224, 224))
            cropped_images.append({
                'image':      crop_resized,
                'class_name': cls_name,
                'class_id':   cls_id,
                'confidence': conf_val,
                'bbox':       [x1, y1, x2, y2],
            })

            save_path = os.path.join(output_dir, f'crop_{cls_name}_{i}.jpg')
            cv2.imwrite(save_path, crop_resized)
            print(f"  ✅ [{cls_name}] conf={conf_val:.0%} → {save_path}")

    # Lưu ảnh có vẽ bounding box
    annotated_path = os.path.join(output_dir, 'annotated_result.jpg')
    cv2.imwrite(annotated_path, img_annotated)
    print(f"\n📸 Ảnh kết quả: {annotated_path}")
    print(f"✂️  Tổng crops: {len(cropped_images)}")

    if not cropped_images:
        print("❌ Không tìm thấy trang phục nào trong ảnh!")

    return cropped_images


if __name__ == '__main__':
    my_best_model = 'weights/best.pt'
    test_image    = 'test_img/test_1.jpeg'

    crops = detect_and_crop(test_image, my_best_model)