# Engine 2 — MobileNetV3-Small đã huấn luyện

Ngày 10/12/2026. Dùng đúng bộ dữ liệu người dùng đã chốt: **400 mẫu air**
S/G/R/T, mỗi chữ 100, và **5.000 Kaggle** S/G/R/T/UNKNOWN, mỗi lớp 1.000.
Không thêm mẫu thô, không sửa nhãn hay xóa ảnh của người dùng.

## 1. Chia dữ liệu phù hợp tình trạng hiện có

Metadata air chỉ có `member01/day01`; không thể làm split độc lập theo ba
người/buổi như kế hoạch ban đầu. Vì người dùng đã chốt dataset, bản này dùng
**same-session development split**, giữ nguyên strict writer split cũ.

| Nguồn | Train | Validation | Test |
|---|---:|---:|---:|
| Air S/G/R/T | 240: 60/chữ | 80: 20/chữ | 80: 20/chữ |
| Kaggle 5 lớp | 4.000: 800/lớp | 500: 100/lớp | 500: 100/lớp |
| Tổng | 4.240 | 580 | 580 |

Air được xếp thời gian theo từng chữ: 60% đầu train, 20% tiếp validation, 20%
cuối test. Public dùng stratified shuffle seed=42. Không trùng ID hoặc hash PNG
giữa các tập. Augmentation chỉ nằm trong train. Public validation/test trong
bản này là tập phụ trợ phát triển, không đại diện trực tiếp cho camera.

`airwrite.split` mặc định vẫn chặn split theo writer khi chưa đủ nhóm; lệnh
`airwrite.development_split` chủ động ghi scope/giới hạn thay vì giả danh split
người độc lập. Manifest và báo cáo nằm trong `data/development_splits/`.

## 2. Chuẩn hóa ảnh và cân bằng nguồn là hai việc riêng

Ảnh dùng cùng canvas 224×224, nền đen, nét trắng, giữ tỉ lệ; grayscale lặp ba
kênh và normalize theo pretrained ImageNet mean/std. Giữ toàn glyph thay vì
center-crop. Train affine nhẹ: xoay ±12°, dịch tối đa 6%, scale 0,9–1,1;
không flip ngang chữ.

Weighted sampling cấp mỗi lớp 20% tổng xác suất. Trong S/G/R/T, 70% xác suất
của lớp là air, 30% public. UNKNOWN chỉ có public nên nhận toàn bộ 20% của lớp.
Do đó tổng kỳ vọng **56% air / 44% public**, không lấy tỉ lệ theo số file 400/5.000.

Quan sát các epoch thực tế: air chiếm khoảng 54,5–56,8% lượt rút mẫu. Có dao
động ngẫu nhiên quanh kỳ vọng 56%; đây không phải tỉ lệ cố định trong mọi batch.
Chi tiết ở `reports/training/sampling_report.json` và lịch sử epoch.

## 3. Quy trình train

MobileNetV3-Small pretrained ImageNet, thay đầu ra thành năm lớp theo thứ tự
`S,G,R,T,UNKNOWN`. Tổng 1.522.981 tham số, checkpoint 6.214.066 byte.

Giai đoạn đầu đóng băng feature extractor, cache feature của ảnh gốc và một
biến thể augmentation mỗi ảnh train rồi học classifier bằng AdamW. Cache là
trung gian, không tính thành mẫu độc lập mới. Sau đó thử fine-tune toàn mạng
với learning rate nhỏ hơn và early stopping.

Checkpoint được chọn theo `0,7 × macro-F1 camera + 0,3 × macro-F1 public` trên
validation. Với camera thiếu lớp UNKNOWN, macro-F1 camera được tính trên bốn
lớp có support, tránh báo max 0,8 do đưa một lớp vắng vào trung bình.

Chạy 13 epoch head rồi ba epoch fine-tune. **Head epoch 10** cho validation tốt
nhất; fine-tune không cải thiện nên không ghi đè checkpoint đó. Việc chọn bản
head là kết quả validation, không phải lấy model ở epoch cuối một cách mặc định.
Thời gian train CPU khoảng 457 giây, dùng hai thread.

![Training curves](../reports/training/training_curves.png)

## 4. Ngưỡng và kết quả test

Ngưỡng được chọn từ validation: **softmax score ≥0,67**, chênh giữa hai lớp
cao nhất **≥0,30**, và top class phải khác UNKNOWN. Đây là điểm model, không
phải xác suất đúng đã được bảo đảm/calibrate về mặt thống kê.

| Phép đo | Kết quả |
|---|---:|
| Accuracy validation air | 80/80 = 100% |
| Accuracy validation Kaggle | 469/500 = 93,8% |
| Accuracy test air | 80/80 = 100% |
| Accuracy test Kaggle | 452/500 = 90,4% |
| Accuracy test tổng | 532/580 = 91,72% |
| Macro-F1 test 5 lớp | 0,9145 |
| Air test được chấp nhận đúng sau ngưỡng | 80/80 |
| UNKNOWN test public bị chấp nhận nhầm sau ngưỡng | 8/100 = 8% |
| Chữ biết trước Kaggle bị chấp nhận sai tác vụ | 1/400 |

Validation UNKNOWN false-accept là 2/100; test là 8/100. Vì vậy **mục tiêu 2%
chưa đạt trên test**, và không được trình bày 2% validation như tỉ lệ bảo đảm.
Ngưỡng không được đổi theo các lỗi test để làm đẹp kết quả.

![Classifier test confusion](../reports/training/test_confusion.png)

Sau ngưỡng, một mẫu biết trước bị từ chối cũng đi vào cột UNKNOWN trong biểu đồ
quyết định; cần phân biệt biểu đồ đó với confusion matrix raw classifier.

![Unknown test errors](../reports/training/unknown_test_errors.png)

UNKNOWN chưa có mẫu air trong dataset chốt nên tỉ lệ từ chối UNKNOWN air là
**chưa đo**, không phải 0% lỗi. Test air còn cùng người/buổi theo metadata; 80/80
không chứng minh tổng quát sang người mới. Model này là checkpoint prototype
để chạy và tích hợp engine tiếp theo, không phải chứng nhận triển khai.

## 5. Bốn lớp + ngưỡng so với năm lớp + ngưỡng

Đã chạy thêm ablation trên **cùng feature ImageNet đóng băng**, chỉ thay head
bốn/năm lớp. Cùng validation, cùng giới hạn UNKNOWN false-accept ≤2% và giới
hạn wrong-command theo từng nguồn. Không dùng test để chọn head hoặc ngưỡng.

| Thiết lập | Camera validation được chấp nhận đúng | UNKNOWN validation nhận nhầm |
|---|---:|---:|
| 4 lớp + ngưỡng | 68/80 = 85% | 2/100 |
| 5 lớp + ngưỡng | 80/80 = 100% | 2/100 |

Bốn lớp phải dùng score khoảng 0,9995 để đạt ràng buộc UNKNOWN nên từ chối cả
một phần chữ camera đúng. Kết quả này ủng hộ năm lớp ở phép thử hiện tại, không
kết luận mọi mô hình năm lớp luôn tốt hơn. Đây không phải hai lần fine-tune
end-to-end độc lập; toàn bộ protocol được lưu ở `four_vs_five_validation.json`.

![Four vs five validation](../reports/training/four_vs_five_validation.png)

Ngưỡng softmax giải quyết việc chấp nhận/từ chối. Overfitting được xử lý bằng
holdout, augmentation train-only, dropout/weight decay và early stopping.

## 6. Dùng model và tái lập

```powershell
python -m airwrite.infer_image examples/engine2/sample_S.png
```

Kết quả gồm label, score, margin, accepted và command_candidate. Lệnh này không
mở SPI. Đầu vào phải là PNG glyph đã render 224×224, không phải ảnh camera thô.
Đã nạp lại checkpoint/calibration và kiểm tra một mẫu mỗi chữ S/G/R/T, đều đúng.
Latency riêng classifier trên CPU hai thread: p50 khoảng 11,3 ms, p95 16,3 ms;
chưa bao gồm camera/person/face/MediaPipe.

Để tái lập trên cùng dataset (Python environment đã có torch/torchvision):

```powershell
python -m airwrite.development_split
python -m airwrite.train_engine --config config/training.json
python -m airwrite.evaluate --manifest data/development_splits/val.jsonl --output reports/training/val_predictions.json
python -m airwrite.calibrate --predictions reports/training/val_predictions.json --output models/calibration.json
python -m airwrite.evaluate --manifest data/development_splits/test.jsonl --output reports/training/test_predictions.json
python tools/report_test.py --predictions reports/training/test_predictions.json --calibration models/calibration.json --output reports/training/test_report.json
```

Mỗi lần đổi model phải chạy lại validation/ngưỡng vì file calibration kiểm tra
SHA-256 checkpoint. Khi đã xem test, không dùng nó như validation cho các vòng
tối ưu rồi báo lại thành một phép thử hoàn toàn mới.

## 7. Kiểm thử và file bàn giao

64 kiểm thử Python đã qua, gồm xác suất nguồn/lớp, giữ nguyên dataset, split
thời gian và leakage, F1 khi vắng lớp, ràng buộc ngưỡng theo nguồn và không báo
tỉ lệ UNKNOWN air chưa đo thành 0%. Model thật đã chạy toàn pipeline train →
validation → chọn ngưỡng → test → nạp lại suy luận.

Model/calibration nằm trong `models/`; cấu hình trong `config/training.json`;
báo cáo, biểu đồ, prediction và error case trong `reports/training/`.

Tham khảo: [Torchvision MobileNetV3-Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html),
[Guo et al. — confidence calibration](https://proceedings.mlr.press/v70/guo17a.html),
[Better Practices for Domain Adaptation](https://proceedings.mlr.press/v224/ericsson23a).
