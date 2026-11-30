# references/REFERENCE_README.md
# Hướng dẫn thư mục References

## Mục đích

Thư mục `references/upstream/` chứa các repository tham khảo đã được clone về.

## Quy tắc BẮT BUỘC

> ❌ **KHÔNG được chỉnh sửa bất kỳ file nào bên trong `upstream/`**
>
> ❌ **KHÔNG được chạy scripts từ upstream khi chưa kiểm tra nội dung**
>
> ❌ **KHÔNG được cài requirements của upstream vào môi trường project**
>
> ✅ **CHỈ đọc, nghiên cứu và học hỏi từ các repository này**

## Repository tham khảo

| Thư mục | Repository | Trạng thái |
|---------|-----------|-----------|
| `fall-detection-vision/` | udayraj28/fall-detection-vision | Chưa clone |
| `Fall-Detection/` | mfarchan-arm/Fall-Detection | Chưa clone |
| `fall-detection-ali/` | Ali-Daher1/fall-detection | Chưa clone |
| `GestureFlow/` | Laidwin/GestureFlow | Chưa clone |
| `HandGestureRecognition/` | harshxmarvel/HandGestureRecognition | Chưa clone |

## Cách clone (nếu muốn)

```bash
# Chỉ clone để đọc – KHÔNG cài requirements của chúng
cd references/upstream

git clone --depth 1 https://github.com/udayraj28/fall-detection-vision
git clone --depth 1 https://github.com/mfarchan-arm/Fall-Detection
git clone --depth 1 https://github.com/Ali-Daher1/fall-detection
git clone --depth 1 https://github.com/Laidwin/GestureFlow
git clone --depth 1 https://github.com/harshxmarvel/HandGestureRecognition
```

> `--depth 1` chỉ clone commit mới nhất, tiết kiệm dung lượng.

## Phân tích đã thực hiện

Xem: `../docs/REFERENCE_PROJECT_ANALYSIS.md`
