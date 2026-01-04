# OCR Text Recognition with CNN-Transformer

Dự án nhận dạng văn bản (OCR) sử dụng kiến trúc CNN-Transformer kết hợp với EasyOCR để phát hiện và nhận dạng văn bản trong ảnh.

## Tính năng

- **Text Detection**: Sử dụng EasyOCR để phát hiện vùng văn bản trong ảnh
- **Text Recognition**: Model CNN-Transformer tùy chỉnh với attention mechanism
- **Attention Visualization**: Trực quan hóa attention weights cho từng ký tự
- **Data Augmentation**: Áp dụng nhiều kỹ thuật augmentation để cải thiện độ chính xác

## Kiến trúc Model

- **Encoder**: ResNet-50 backbone với projection layer
- **Decoder**: Transformer decoder với custom attention layer
- **Positional Embedding**: Riêng biệt cho encoder và decoder
- **Beam Search**: Decoding với beam search để cải thiện kết quả

## Cài đặt

### Yêu cầu

- Python 3.8+
- CUDA (khuyến nghị cho training)

### Cài đặt dependencies

```bash
pip install -r requirements.txt
```

## Dataset

Dataset được lưu trữ tại: [Google Drive](https://drive.google.com/drive/u/1/folders/1ggHpKXIuZq2mi7ZtOcWyAoc0sFGV_n7a)

Cấu trúc thư mục:
```
├── Train/              # Ảnh training
├── Annotation/         # Ground truth annotations
│   └── groundtruth_polygonal_annotation/
│       └── Train/
└── images_crops/       # Ảnh đã crop (được tạo tự động)
```

## Sử dụng

### 1. Chuẩn bị dữ liệu

Chạy script detection để crop các vùng văn bản:

```bash
python detection.py
```

Script này sẽ:
- Phát hiện vùng văn bản bằng EasyOCR
- Crop các vùng văn bản
- Tạo file `labels.txt` chứa annotations

### 2. Training Model

```bash
python regconition.py
```

Tham số training:
- Batch size: 64
- Epochs: 100 (với early stopping)
- Learning rate: 3e-4
- Optimizer: Adam với weight decay
- Scheduler: ReduceLROnPlateau + Warm-up

Model tốt nhất sẽ được lưu tại `cr_recognizer2.pt`

### 3. Inference

```bash
python ocr.py
```

Chỉnh sửa `input_image_path` trong file để test với ảnh khác.

## Kết quả

- Model được đánh giá bằng CER (Character Error Rate) và WER (Word Error Rate)
- Attention visualization được lưu trong thư mục `test_detect_recognition_vis/`
- Loss curve được lưu tại `loss_curve.png`

## Cấu trúc Project

```
├── detection.py           # Script phát hiện và crop văn bản
├── regconition.py         # Script training model
├── ocr.py                 # Script inference với visualization
├── Attention_Mechanism.ipynb  # Notebook về attention mechanism
├── Flash_Attention.ipynb      # Notebook về flash attention
├── CNN_transformers_ORC.pdf   # Tài liệu tham khảo
├── linkDataset.txt        # Link download dataset
└── requirements.txt       # Dependencies

```

## Charset hỗ trợ

```
abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,-!?'"
```

## Tác giả

[Tên của bạn]

## License

MIT License
