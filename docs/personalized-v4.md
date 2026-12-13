> Tài liệu lịch sử v4. Bản hiện tại: [UNKNOWN v5](personalized-v5.md).

# UNKNOWN v4 — mở rộng nét S/G được xác nhận

Model chính v0.9.3: `models/experiments/personalized_v4/classifier.pt`.
SHA-256: `d6ed02170245eac1b33b79c8f467ea3d15bdd98c20d7d5f144ffa73e4524d997`.
Dung lượng 10.255.418 byte. Chỉ nạp một model; các bản cũ giữ cục bộ để tra cứu.

## Phần đã học thêm

Tổng 12 mẫu thật do người dùng xác nhận: 5 S và 7 G, gồm hai mẫu ở v3 và mười
mẫu biên gửi sau đó. Đối chiếu đúng ảnh lưu bằng số điểm, thời lượng, điểm
dự đoán và nét glyph; không gán nhãn các mẫu live khác chỉ vì model đoán S/G.
Ảnh/dự đoán live-eval gốc không sửa. Bản sao có nhãn và biến thể nằm trong
tập phát triển riêng; 12 mẫu này thuộc train, không phải test độc lập.

Thay một vùng rất hẹp cho mỗi chữ bằng các vùng hỗ trợ từ mẫu thật và biến
thể của chính mẫu đó: 60 điểm neo cho 12 mẫu. Vùng của mỗi mẫu vẫn bị giới
hạn bởi ví dụ đối nghịch trong train. Khi nhiều vùng cùng nhãn khớp, lấy
mức hỗ trợ lớn nhất, không cộng dồn. Lớp từ chối known/unknown vẫn hoạt động;
softmax cao không tự vượt qua lớp này.

Trọng số CNN gốc, ngưỡng softmax 0,95 và margin 0,90 giữ nguyên. Có 956 vector
hỗ trợ chữ và 2.474 vector UNKNOWN. Lựa chọn điểm vận hành chỉ dùng validation.
Không lấy mẫu cá nhân, test hoặc hình kiểm tra bổ sung để chọn ngưỡng.

## Kiểm tra

| Kiểm tra | Kết quả |
|---|---:|
| 12 mẫu thật đã học | 12/12 chấp nhận đúng |
| S trong camera test phát triển cũ | 20/20 chấp nhận đúng |
| G trong camera test phát triển cũ | 20/20 chấp nhận đúng |
| R/T trong camera test phát triển cũ | 40/40 chấp nhận đúng |
| Sáu hình lạ từng báo | 6/6 từ chối |
| 320 hình học hồi quy + 240 hình bổ sung | 0/560 chấp nhận nhầm |
| UNKNOWN public test phát triển cũ | 0/100 chấp nhận nhầm |
| Chữ public test phát triển cũ | 204/400 chấp nhận đúng |
| Camera + nét thưa tổng hợp ở validation | 160/240 chấp nhận đúng |

Đây là bộ kiểm tra hữu hạn. 12 mẫu đã học chỉ chứng minh khả năng fit các
mẫu được yêu cầu; không phải độ chính xác trên lần viết mới. Model vẫn thiên
về từ chối và có thể bỏ sót chữ hợp lệ. Xoắn ốc đã có trong train tổng hợp,
nên kết quả xoắn ốc là hồi quy, không phải đánh giá họ hình chưa từng thấy.

## Chạy và kiểm tra lại

Chạy `Start-Recognition.ps1`, mở `http://127.0.0.1:8766/` bằng Chrome/Edge và
F5 sau khi cập nhật. Model ID phải là `personalized_v4`, tên hiển thị
`UNKNOWN v4 · nét S/G cá nhân`. Viết mới xen kẽ S/G, R/T và hình lạ; nhãn thật
chỉ xác nhận sau dự đoán. Kết quả v3 và v4 được thống kê theo ID riêng.

Inference đầy đủ phải dùng `airwrite.model.Classifier` cùng lớp
`airwrite.personalized_metric.PersonalizedMetric`. Khi xuất ONNX/TensorRT,
cần đưa cả lớp hỗ trợ và từ chối vào bản triển khai; chỉ xuất CNN không phải
engine này. Model vẫn chạy trên PC/Jetson, Bluepill chỉ nhận hai byte.
SPI web là dry-run, chưa kiểm tra phần cứng.

Trainer: `tools/train_personalization_metric.py`; tập được phép dùng ở
`airwrite/personalization_data.py`. Báo cáo cục bộ trong
`reports/experiments/personalized_v4/`: `metric_training.json`, `evaluation.json`,
`additional_stress.json`, `pytest.xml`. Dữ liệu/ID mẫu và log không đưa lên Git.
