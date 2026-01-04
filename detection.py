import os
import cv2
import numpy as np
import easyocr
import logging
import matplotlib.pyplot as plt

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==== CONFIG ====
splits = ["Train"]  # Chỉ chạy trên tập Train
image_dir = "Train"
label_dir = "Annotation/groundtruth_polygonal_annotation/Train"
crop_output_root = "images_crops"
label_output_path = os.path.join(crop_output_root, "labels.txt")

# Tạo thư mục cha của label_output_path trước khi mở file
os.makedirs(os.path.dirname(label_output_path), exist_ok=True)

# ==== CHARSET ENGLISH ====
charset = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,-!?\'\""

# ==== HÀM PHỤ ====
def read_ground_truth(gt_path):
    regions = []
    with open(gt_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                parts = line.strip().split(',')
                x_part = parts[0].replace('x: [[', '').replace(']]', '')
                y_part = parts[1].replace('y: [[', '').replace(']]', '')
                x_coords = list(map(int, x_part.split()))
                y_coords = list(map(int, y_part.split()))
                if len(x_coords) != len(y_coords) or len(x_coords) < 3:
                    continue
                coords = [(x_coords[i], y_coords[i]) for i in range(len(x_coords))]
                transcription = parts[-1].replace("transcriptions: [u'", '').replace("']", '').strip()  # Loại bỏ khoảng trắng
                logging.debug(f"Transcription before filter: '{transcription}'")
                if transcription and transcription != '#':
                    regions.append({"coords": coords, "transcription": transcription})
                else:
                    logging.debug(f"Skipped transcription: '{transcription}' (empty or '#')")
            except Exception as e:
                logging.warning(f"⚠️ GT lỗi: {line.strip()} | {e}")
    return regions

def compute_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union_area = w1 * h1 + w2 * h2 - inter_area
    return inter_area / union_area if union_area > 0 else 0

def crop_polygon(image, coords):
    coords = np.array(coords, dtype=np.float32)
    if coords.shape[0] != 4:
        x, y, w, h = cv2.boundingRect(coords.astype(np.int32))
        return image[y:y+h, x:x+w]
    width = int(max(np.linalg.norm(coords[0] - coords[1]), np.linalg.norm(coords[2] - coords[3])))
    height = int(max(np.linalg.norm(coords[0] - coords[3]), np.linalg.norm(coords[1] - coords[2])))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(coords, dst)
    warped = cv2.warpPerspective(image, M, (width, height))
    return warped

# ==== Bắt đầu xử lý tập Train ====
reader = easyocr.Reader(['en'], gpu=True)
saved_total = 0
skipped_invalid_charset_total = 0

with open(label_output_path, "w", encoding="utf-8") as label_file:
    for split in splits:
        # Định nghĩa đường dẫn tương đối
        base_image_dir = os.path.join(split)
        base_gt_dir = os.path.join(label_dir)
        crop_output_dir = os.path.join(crop_output_root, split)
        debug_vis_dir = os.path.join(crop_output_dir, "debug_vis")
        os.makedirs(crop_output_dir, exist_ok=True)
        os.makedirs(debug_vis_dir, exist_ok=True)

        # Xóa toàn bộ file cũ trước khi crop
        for f in os.listdir(crop_output_dir):
            fp = os.path.join(crop_output_dir, f)
            if os.path.isfile(fp):
                os.remove(fp)
        for f in os.listdir(debug_vis_dir):
            fp = os.path.join(debug_vis_dir, f)
            if os.path.isfile(fp):
                os.remove(fp)
        logging.info(f"🧹 Đã xóa dữ liệu cũ trong {crop_output_dir} và {debug_vis_dir}")

        image_files = sorted([f for f in os.listdir(base_image_dir) if f.endswith(".jpg")])
        for image_file in image_files:
            image_path = os.path.join(base_image_dir, image_file)
            gt_path = os.path.join(base_gt_dir, image_file.replace(".jpg", ".txt").replace("img", "poly_gt_img"))

            image = cv2.imread(image_path)
            if image is None or not os.path.exists(gt_path):
                logging.warning(f"⚠️ Bỏ qua ảnh {image_file}, thiếu ảnh hoặc GT")
                continue

            image = cv2.convertScaleAbs(image, alpha=1.5, beta=0)
            h, w = image.shape[:2]
            if h > 2000 or w > 2000:
                scale = min(2000/h, 2000/w)
                image = cv2.resize(image, (int(w*scale), int(h*scale)))

            try:
                detected = reader.readtext(image, text_threshold=0.5, low_text=0.5)
                detected_regions = [res[0] for res in detected]
            except Exception as e:
                logging.warning(f"❌ EasyOCR fail on {image_file}: {e}")
                detected_regions = []

            anno_regions = read_ground_truth(gt_path)
            logging.info(f"🔍 {split}/{image_file}: GT {len(anno_regions)} | OCR {len(detected_regions)}")

            image_copy = image.copy()
            skipped_invalid_charset_image = 0

            for i, anno in enumerate(anno_regions):
                trans = anno['transcription'].strip()
                # Kiểm tra lại transcription trước khi lưu
                if trans == '#' or not trans:
                    logging.debug(f"Skipped saving crop for {image_file}, crop {i}: transcription is '#' or empty")
                    continue

                if any(c not in charset for c in trans):
                    skipped_invalid_charset_total += 1
                    skipped_invalid_charset_image += 1
                    logging.info(f"🚫 Bỏ qua vì không hợp charset: {trans}")
                    continue

                anno_box = cv2.boundingRect(np.array(anno['coords'], dtype=np.int32))
                best_det, best_iou = None, 0
                for det in detected_regions:
                    iou = compute_iou(anno_box, cv2.boundingRect(np.array(det, dtype=np.int32)))
                    if iou > best_iou and iou > 0.3:
                        best_iou = iou
                        best_det = det

                selected_coords = best_det if best_det else anno['coords']
                crop = crop_polygon(image, selected_coords)
                if crop is not None and crop.shape[0] > 5 and crop.shape[1] > 5:
                    fname_crop = f"{split}_{image_file.replace('.jpg','')}_crop_{i}.jpg"
                    path_crop = os.path.join(crop_output_dir, fname_crop)
                    cv2.imwrite(path_crop, crop)

                    x_coords = [str(p[0]) for p in selected_coords]
                    y_coords = [str(p[1]) for p in selected_coords]
                    label_line = f"{split}/{fname_crop}, x: [[{' '.join(x_coords)}]], y: [[{' '.join(y_coords)}]], transcriptions: [u'{trans}']\n"
                    label_file.write(label_line)

                    poly_pts = np.array(selected_coords, dtype=np.int32)
                    cv2.polylines(image_copy, [poly_pts], isClosed=True, color=(0,255,0) if best_det else (0,0,255), thickness=2)
                    cv2.putText(image_copy, trans, tuple(poly_pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

                    saved_total += 1
                    logging.info(f"✅ Saved: {fname_crop} | Text: {trans}")

            if skipped_invalid_charset_image > 0:
                logging.info(f"❌ {image_file}: Bỏ {skipped_invalid_charset_image} vùng vì sai charset")

            debug_save_path = os.path.join(debug_vis_dir, image_file)
            cv2.imwrite(debug_save_path, image_copy)

logging.info(f"🌟 Hoàn tất. Đã lưu {saved_total} crop và label vào {crop_output_root}")
logging.info(f"🚮 Tổng số vùng bị loại vì sai charset: {skipped_invalid_charset_total}")