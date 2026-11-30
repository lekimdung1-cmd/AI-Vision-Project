# docs/LICENSES_AND_ATTRIBUTION.md
# Giấy phép và Attribution – AI Vision System

> Tài liệu này theo dõi license của tất cả dependency, framework, dataset và
> repository tham khảo được sử dụng trong dự án.
>
> **Quy tắc**: Trước khi sử dụng bất kỳ code, model hay data nào từ nguồn bên ngoài,
> phải kiểm tra và ghi lại vào tài liệu này.

---

## 1. FRAMEWORK VÀ THƯ VIỆN CHÍNH

| Package | Version | License | Ghi chú thương mại |
|---------|---------|---------|-------------------|
| **PyTorch** | 2.2.2 | BSD-3-Clause | ✅ Cho phép commercial |
| **torchvision** | 0.17.2 | BSD-3-Clause | ✅ Cho phép commercial |
| **Ultralytics YOLO** | 8.0.26+ | **AGPL-3.0** | ⚠️ Xem ghi chú bên dưới |
| **OpenCV** | 4.9.0.80 | Apache 2.0 | ✅ Cho phép commercial |
| **MediaPipe** | (cần cài) | Apache 2.0 | ✅ Cho phép commercial |
| **scikit-learn** | 1.7.2 | BSD-3-Clause | ✅ Cho phép commercial |
| **NumPy** | 1.26.4 | BSD-3-Clause | ✅ Cho phép commercial |
| **SciPy** | 1.15.3 | BSD-3-Clause | ✅ Cho phép commercial |
| **PyTorch Lightning** | 2.1.3 | Apache 2.0 | ✅ Cho phép commercial |

---

## 2. ⚠️ ULTRALYTICS YOLO – AGPL-3.0 Chi tiết

### AGPL-3.0 nghĩa là gì?

**AGPL-3.0** (GNU Affero General Public License v3.0) là **giấy phép copyleft mạnh**:

```
Bạn ĐƯỢC PHÉP:
  ✅ Dùng cho học tập và nghiên cứu
  ✅ Modify source code
  ✅ Phân phối (nếu tuân thủ điều kiện)
  ✅ Sử dụng thương mại (NẾU tuân thủ điều kiện)

Điều kiện bắt buộc:
  ⚠️ Nếu distribute software → phải open-source toàn bộ app dưới AGPL-3.0
  ⚠️ Nếu chạy như web service/SaaS → phải cung cấp source code cho users
  ⚠️ Model weights được fine-tune từ Ultralytics → cũng bị AGPL-3.0 cover
  ⚠️ Dùng cho internal business tool → vẫn phải open-source nếu distribute
```

### Ảnh hưởng đến dự án này

| Mục đích sử dụng | Có thể dùng AGPL miễn phí? |
|-----------------|--------------------------|
| Học tập, nghiên cứu cá nhân | ✅ Hoàn toàn được |
| Dự án mã nguồn mở (public repo) | ✅ Được (nếu repo dưới AGPL) |
| Demo nội bộ, không distribute | ✅ Thường được |
| Sản phẩm thương mại closed-source | ❌ Cần Enterprise License |
| SaaS/Web service có users bên ngoài | ❌ Cần Enterprise License |
| Publish model fine-tuned từ YOLO weights | ⚠️ Cần đánh giá kỹ |

**Quyết định hiện tại:**
- Dự án này là **học tập và nghiên cứu** → được phép dùng AGPL-3.0 miễn phí
- **Nếu sau này muốn commercial deployment** → phải đánh giá lại và xem xét:
  1. Mua Ultralytics Enterprise License
  2. Chuyển sang alternative (RT-DETR Apache 2.0, YOLOX MIT, v.v.)

### Model Weights License

YOLO pretrained weights được phân phối bởi Ultralytics:
- Cần kiểm tra `LICENSE` trong từng model download
- Thường cũng dưới AGPL-3.0 hoặc điều kiện tương tự

---

## 3. MEDIAPIPE – Apache 2.0 Chi tiết

```
Apache 2.0 cho phép:
  ✅ Sử dụng thương mại
  ✅ Modify và distribute
  ✅ Sublicense
  ✅ Private use

Điều kiện:
  📝 Giữ nguyên copyright notice
  📝 Ghi attribution nếu redistribute
  📝 Thông báo thay đổi quan trọng

Attribution:
  MediaPipe © Google LLC, Apache 2.0
  https://github.com/google-ai-edge/mediapipe
```

---

## 4. REFERENCE REPOSITORIES

### Ref 1: udayraj28/fall-detection-vision

| Thông tin | Giá trị |
|-----------|---------|
| URL | https://github.com/udayraj28/fall-detection-vision |
| License | **Chưa xác nhận** – không tìm thấy LICENSE file |
| README | Ghi "educational and research purposes" |
| Trạng thái sử dụng | ❌ Chỉ dùng làm tài liệu tham khảo kiến trúc |
| Code được dùng | KHÔNG |
| Cần làm | Liên hệ tác giả nếu muốn sử dụng code |

### Ref 2: mfarchan-arm/Fall-Detection

| Thông tin | Giá trị |
|-----------|---------|
| URL | https://github.com/mfarchan-arm/Fall-Detection |
| License | **Chưa xác nhận** – không tìm thấy LICENSE file |
| Trạng thái sử dụng | ❌ Chỉ dùng làm tài liệu tham khảo thiết kế |
| Code được dùng | KHÔNG |
| Cần làm | Kiểm tra repo trực tiếp, liên hệ tác giả |

### Ref 3: Ali-Daher1/fall-detection

| Thông tin | Giá trị |
|-----------|---------|
| URL | https://github.com/Ali-Daher1/fall-detection |
| License | **Chưa xác nhận** |
| Trạng thái sử dụng | ❌ Chỉ tham khảo kỹ thuật |
| Code được dùng | KHÔNG |
| Cần làm | Kiểm tra repo trực tiếp |

### Ref 4: Laidwin/GestureFlow

| Thông tin | Giá trị |
|-----------|---------|
| URL | https://github.com/Laidwin/GestureFlow |
| License | **MIT** (theo repository) |
| Cho phép | ✅ Sử dụng, modify, distribute, commercial |
| Yêu cầu | Giữ copyright notice |
| Trạng thái sử dụng | ✅ Học ý tưởng feature engineering |
| Code được dùng | KHÔNG (chỉ học concept) |
| Nếu dùng code | Phải giữ nguyên copyright notice của Laidwin |

**MIT License Text (Laidwin/GestureFlow):**
```
Copyright (c) [Year] Laidwin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

### Ref 5: harshxmarvel/HandGestureRecognition

| Thông tin | Giá trị |
|-----------|---------|
| URL | https://github.com/harshxmarvel/HandGestureRecognition |
| License | **MIT** (theo repository) |
| Cho phép | ✅ Sử dụng, modify, distribute, commercial |
| Trạng thái sử dụng | ✅ So sánh RF vs MLP approach |
| Code được dùng | KHÔNG (chỉ học concept) |

---

## 5. DATASETS

### Hand Gesture Dataset (Tự thu thập)

| Thông tin | Giá trị |
|-----------|---------|
| Nguồn | Tự thu thập từ webcam |
| License | Thuộc dự án này |
| Người trong data | Phải có sự đồng ý rõ ràng |
| Hạn chế | Chỉ dùng cho dự án này |

### Fall Detection Datasets (Công khai – chưa tải)

| Dataset | License | Research Use | Commercial |
|---------|---------|-------------|-----------|
| GMDCSA-24 | CC BY 4.0 | ✅ | ✅ (với attribution) |
| Le2i Fall | Research only | ✅ | ❌ |
| UR Fall | CC BY-NC-SA 4.0 | ✅ | ❌ |

> ⚠️ **CHƯA TẢI bất kỳ dataset nào. Cần xác nhận từ người dùng trước.**

---

## 6. ATTRIBUTION TEMPLATE

Khi sử dụng dữ liệu từ nguồn bên ngoài, phải thêm vào báo cáo:

```
# GMDCSA-24 Attribution
Dutta, M., Leo, I. A., Hameed, I. A. (2024). 
GMDCSA24: A Dataset for Human Fall Detection in Videos. 
Data in Brief. DOI: [doi]

# MediaPipe Attribution  
Google LLC. (2023). MediaPipe. Apache License 2.0.
https://github.com/google-ai-edge/mediapipe

# Ultralytics YOLO Attribution
Ultralytics. (2023). YOLOv8/YOLO11. AGPL-3.0.
https://github.com/ultralytics/ultralytics
```

---

## 7. CHECKLIST TRƯỚC KHI COMMIT CODE

```
Trước mỗi lần commit code có sử dụng component từ nguồn ngoài:
  □ License đã được kiểm tra và ghi vào tài liệu này
  □ Nếu MIT: Copyright notice được giữ nguyên
  □ Nếu Apache 2.0: Attribution được thêm vào docs
  □ Nếu AGPL-3.0: Đánh giá impact và document rõ
  □ Nếu "Educational use only": Chỉ tham khảo, không copy code
  □ Dataset được dùng có license phù hợp với mục đích
  □ Không có thông tin cá nhân (PII) trong dữ liệu commit
  □ Không có API keys, secrets trong code
```

---

## 8. DANH SÁCH CẦN XÁC NHẬN (TODO)

| Item | Trạng thái | Hành động cần làm |
|------|-----------|------------------|
| Clone Ref 1 để kiểm tra LICENSE | ⏳ | Clone repo, kiểm tra file LICENSE |
| Clone Ref 2 để kiểm tra LICENSE | ⏳ | Clone repo, kiểm tra file LICENSE |
| Clone Ref 3 để kiểm tra LICENSE | ⏳ | Clone repo, kiểm tra file LICENSE |
| Xác nhận YOLO11 weights license | ⏳ | Download và đọc LICENSE trong weights |
| Xác nhận GMDCSA-24 download | ⏳ | Chờ người dùng approve |
| Chọn fall dataset phù hợp | ⏳ | Quyết định sau khi review |
| Kiểm tra Python 3.10 mediapipe license | ⏳ | pip show mediapipe sau khi cài |

---

*Cập nhật: 2026-11-30 | Người review: AI Vision Team*
*Tài liệu này phải được cập nhật mỗi khi thêm dependency mới vào dự án.*
