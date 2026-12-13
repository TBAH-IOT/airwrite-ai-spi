# UNKNOWN v5 — học mở rộng S/G và giữ lớp từ chối

Model chính v0.10.0: `models/experiments/personalized_v5/classifier.pt`.
SHA-256: `c331363a3273d9227d5f336bc60a9976f5afd9a62550310c35451dcbb4e23fe1`.
Dung lượng 11.044.544 byte. Web chỉ nạp một checkpoint này.

## Thay đổi

V4 vẫn bỏ sót nhiều nét S/G hợp lệ. V5 học thêm một mạng S/G/OTHER trên đặc
trưng MobileNet đã đóng băng, bên cạnh các vùng hỗ trợ nét cá nhân. Mạng học
với lấy mẫu cân bằng nguồn: S/G tổng 40%, OTHER tổng 60%; mẫu cá nhân chiếm
12% tổng xác suất lấy mẫu. Các nguồn còn lại gồm camera gốc, biến thể thưa
điểm, chữ public, nét public đã chuẩn hóa và dữ liệu âm tổng hợp.

Có 22 mẫu cá nhân được người dùng xác nhận (9 S, 13 G), mỗi mẫu gốc và 31
biến thể nhẹ dùng trong train. Không tự gán nhãn hoặc quét toàn bộ live-eval
để đưa vào train. Ảnh và dự đoán live-eval gốc được giữ nguyên. Các bản sao
train và biến thể không phải mẫu kiểm tra độc lập.

Mạng S/G/OTHER chỉ đề xuất S/G khi vượt ngưỡng 0,99 được chọn trên validation;
không ghi đè dự đoán R/T của CNN gốc. Một khớp vùng cá nhân yếu không chặn
mạng này; khớp đủ mạnh được giữ. Các đề xuất không được cộng dồn. Sau đó lớp
so sánh với hỗ trợ chữ và UNKNOWN vẫn có quyền từ chối. Ngưỡng quyết định
cuối vẫn là score 0,95 và margin 0,90. Điểm softmax không phải xác suất bảo
đảm chữ đúng trong thực tế.

Dữ liệu âm có thêm các đa giác khép kín từ seed riêng cho train/validation,
sau khi kiểm tra phát hiện một ngũ giác bị nhận nhầm. Hình kiểm tra cụ thể
không được chép vào train. Các lần kiểm tra họ đa giác và xoắn ốc sau đó là
hồi quy, không phải bằng chứng về họ hình hoàn toàn chưa từng được học.

Một lỗi độc lập nằm trước model: chữ đủ hình nhưng chỉ có 11 điểm bị chặn
bởi mức tối thiểu 12 điểm. Nhận dạng trực tiếp nay nhận từ 8 điểm quan sát
thật; các kiểm tra thời gian, độ rộng nét, độ dài đường đi và tracking vẫn
áp dụng. Không nội suy để giả tăng số điểm. Collector thu dữ liệu vẫn giữ
mức 12 điểm. Giao diện hiển thị thêm chữ số khi điểm gần ngưỡng để tránh
94,965% bị làm tròn thành 95,0% và gây hiểu nhầm.

## Kết quả kiểm tra

| Phạm vi | Kết quả |
|---|---:|
| 22 mẫu cá nhân đã học — kiểm tra fit train | 22/22 chấp nhận đúng |
| Mẫu S mới nhất giữ ngoài train/calibration | Chấp nhận S, score 95,22% |
| Camera + biến thể thưa điểm ở validation | 215/240; v4 là 160/240 |
| UNKNOWN ở validation, gồm hình tổng hợp | 0/556 chấp nhận nhầm |
| Camera test phát triển cũ | 80/80 chấp nhận đúng |
| Chữ public test phát triển cũ | 204/400 chấp nhận đúng |
| UNKNOWN public test phát triển cũ | 0/100 chấp nhận nhầm |
| Sáu hình lạ đã báo | 6/6 từ chối |
| 320 hình hồi quy + 240 hình kiểm tra bổ sung | 0/560 chấp nhận nhầm |
| Kiểm thử Python | 208 passed |

Mẫu S giữ ngoài train đã được chạy chẩn đoán ở cả bản thử trước và bản cuối;
đây là một mẫu kiểm tra cụ thể, không phải ước lượng độ chính xác cho buổi hay
người mới. Validation được dùng để chọn mô hình/ngưỡng, không phải test độc
lập. Không dùng các ảnh test/diagnostic cụ thể để train hoặc chọn ngưỡng.
Kiến trúc đã được điều chỉnh sau lỗi diagnostic nên kết quả hồi quy không
được coi là ước lượng không thiên lệch. Cần tiếp tục viết mới xen kẽ S/G/R/T,
chữ khác và hình lạ. V5 vẫn thiên về từ chối và có thể bỏ sót nét hợp lệ;
chưa có tập UNKNOWN camera độc lập đủ lớn.

Kiểm tra luồng model → SPI dry-run đạt: bốn lệnh đúng hai byte, chặn phát
lặp và từ chối một nét ngang. 800 file camera gốc không thay đổi.

## Chạy lại và tích hợp

Mở `http://127.0.0.1:8766/`, F5; tên hiển thị phải là
`UNKNOWN v5 · S/G học mở rộng`. Cấu hình model là `personalized_v5`.

Inference đầy đủ dùng `airwrite.model.Classifier`. Checkpoint gồm CNN,
vùng hỗ trợ cá nhân, mạng S/G/OTHER và lớp từ chối known/unknown. Xuất riêng
`classifier.model` sẽ mất các phần quyết định này; ONNX/TensorRT phải mang
đủ luồng. AI chạy trên PC/Jetson, Bluepill chỉ nhận hai byte. SPI trên web
vẫn là mô phỏng; chưa nghiệm thu phần cứng hoặc firmware STM32.

Trainer: `tools/train_personalization_metric.py --cache-dir <cache> --train-sg-specialist`.
Trainer cần bộ dữ liệu/caches cục bộ, không có trong GitHub. Báo cáo cục bộ:
`reports/experiments/personalized_v5/{metric_training,evaluation,additional_stress,heldout_latest_s}.json`
và `pytest.xml`. Checkpoint/calibration đi cùng nhau và được kiểm tra hash
bằng `tools/verify_model_assets.py`.
