# UNKNOWN v3 — học nét S/G, ưu tiên từ chối hình lạ

Bản chính v0.9.2 dùng một checkpoint `models/experiments/personalized_v3/classifier.pt`.
SHA-256: `8e7b027d8d7e8f0e2f0cd05b787dd216d76d1c15a18a9377e76c9a138c8ec030`.
Dung lượng 10.119.994 byte. Không nạp model 100 mẫu hoặc model đối chiếu.

## Dữ liệu và cơ chế học

Hai ví dụ S/G được người dùng xác nhận đã được sao chép sang tập phát triển
riêng. Ảnh, dự đoán và metadata live-eval gốc giữ nguyên. Hai mẫu và các biến
thể thuộc **train**, không phải test độc lập. Không lấy nhãn tự dự đoán của
những mẫu live khác làm nhãn huấn luyện.

Trọng số CNN/classifier v2 giữ nguyên. Cùng checkpoint có thêm lớp học vùng
đặc trưng cục bộ S/G và lớp kiểm tra hỗ trợ known/unknown. Vùng S/G được giới
hạn theo khoảng cách tới ví dụ đối nghịch trong train. Có 898 vector hỗ trợ
chữ và 2.474 vector UNKNOWN từ train, gồm 240 xoắn ốc tổng hợp seed riêng.
Giới hạn khoảng cách chọn trên validation, gồm 60 xoắn ốc seed khác; không
dùng test hoặc hai mẫu cá nhân để chọn ngưỡng từ chối.

Giữ softmax 0,95 và margin 0,90. Lớp độ gần có thể từ chối softmax cao;
trường hợp đó không tạo mã chữ SPI. Dữ liệu tăng cường gồm 960 quỹ đạo thưa,
400 kiểu nét public và 62 biến thể từ hai mẫu cá nhân. Biến thể không phải
mẫu thật độc lập. Dữ liệu nằm trong `data/experiments/`, không đưa lên Git.

## Kết quả model đã đóng băng

| Bộ kiểm tra | v2 | Bản cá nhân hóa |
|---|---:|---:|
| Hai mẫu S/G dùng để học | Cả hai bị từ chối | Cả hai chấp nhận |
| Sáu hình lạ từng báo | 6/6 từ chối | 6/6 từ chối |
| 320 hình học hồi quy | 11 nhận nhầm | 0 nhận nhầm |
| 240 hình học bổ sung | — | 0 nhận nhầm |
| Chữ camera test phát triển cũ | 80/80 chấp nhận đúng | 80/80 chấp nhận đúng |
| UNKNOWN public test cũ | 3/100 nhận nhầm | 0/100 nhận nhầm |
| Chữ public test cũ | 332/400 chấp nhận đúng | 204/400 chấp nhận đúng |

240 hình bổ sung gồm tim, vô cực, cỏ ba lá, dấu thăng, mũi tên và ngũ giác;
không dùng để fit/calibrate. Xoắn ốc nay là một họ có trong train tổng hợp,
nên kiểm tra nó là hồi quy, không phải bằng chứng về họ hình chưa từng thấy.
Số 0 lỗi trên những bộ hữu hạn này không chứng minh từ chối mọi hình lạ.

**Đánh đổi:** từ chối nhiều chữ public và nét biến dạng hơn. Validation camera
gốc + biến thể thưa có 155/240 chấp nhận đúng. Không dùng 80/80 cũ để tuyên bố
mọi lần viết mới đều đúng. Hai mẫu cá nhân đạt khoảng 99,6% điểm đầu ra sau
lớp cá nhân hóa; đây là điểm model, không phải độ chính xác camera mới.
Cần viết mới xen kẽ S/G/R/T và hình lạ để nghiệm thu.

## Chạy và chuyển lên phần cứng

Chạy `Start-Recognition.ps1`, mở `http://127.0.0.1:8766/` bằng Chrome/Edge và
tải lại trang sau khi đổi phiên bản. ID model `personalized_v3` giữ thống kê
riêng với v2. Inference phải gọi `airwrite.model.Classifier`, bao gồm lớp ở
`airwrite/personalized_metric.py`. Xuất ONNX/TensorRT phải chuyển cả lớp RBF/
hỗ trợ và kiểm tra quyết định tương đương. Chỉ xuất `classifier.model` sẽ
thiếu cá nhân hóa và từ chối; đó không phải engine v3 đầy đủ.

Model chạy trên PC/Jetson; Bluepill chỉ nhận hai byte. Web vẫn dry-run,
`deployment_confirmed=false`. Chưa kiểm tra Jetson/Bluepill thật.

## Mã và báo cáo

`airwrite/personalization_data.py` quản lý dữ liệu được cho phép và seed.
`tools/train_personalization_metric.py` xây checkpoint được chọn.
`tools/train_personalization.py` là thí nghiệm head, xuất vào thư mục riêng.
`tools/evaluate_personalization.py` và `tools/stress_personalized.py` kiểm tra
model đóng băng, không fit/calibrate. Báo cáo cục bộ trong
`reports/experiments/personalized_v3/`: `metric_training.json`, `evaluation.json`,
`additional_stress.json`. Các báo cáo có ID mẫu không đưa lên Git.
