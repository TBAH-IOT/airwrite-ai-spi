# UNKNOWN v2 — phạm vi sửa, kiểm tra và giới hạn

Bản chính trên web cổng 8766 đã chuyển sang `unknown_v2`. Bộ nhận dạng vẫn có
năm lớp S/G/R/T/UNKNOWN và giữ cách điều khiển bằng tay. Bản cũ ở card đối chiếu
được giữ để nhìn thấy khác biệt; hai bản dùng ID và hash riêng trong nhật ký.

## Nguyên nhân và cách sửa

Trước đây, camera chỉ có mẫu S/G/R/T; toàn bộ UNKNOWN đến từ ảnh Kaggle. Đúng
80/80 chữ camera ở tập cũ không kiểm tra được việc từ chối nét ngoài nhóm trên
camera. Các ảnh người dùng báo xác nhận điểm softmax cao vẫn có thể nhận sai:
nét ngang bị đoán T 99,8%, Z bị đoán T 97,2%, P/H/K bị đoán R.

Đã huấn luyện lại head MobileNetV3-Small, giữ backbone và checkpoint gốc:

- Giữ toàn bộ train gốc 4.240 mẫu, cân bằng lớp và nguồn.
- Thêm 1.434 mẫu âm tổng hợp riêng: 800 chữ ngoài nhóm từ train Kaggle được
  skeleton hóa rồi dựng nét rộng 7; 240 tiền tố chỉ 15–35% quỹ đạo từ camera
  train; 394 nét đơn nhiều hướng/elbow/ellipse/zigzag/cross, đã bỏ trùng raster.
- Validation thêm 296 mẫu âm: 100 chữ kiểu nét từ public validation, 80 tiền
  tố từ camera validation và 116 hình cơ bản seed khác. Giữ split theo mẫu gốc,
  kiểm tra không trùng ảnh giữa train và validation.
- Khối lượng lấy mẫu: mỗi lớp 20%; trong bốn lớp biết trước, camera/public là
  70/30. Trong UNKNOWN: public gốc 20%, public dựng kiểu nét 40%, quỹ đạo/hình
  tổng hợp 40%. Không để số lượng dữ liệu tổng hợp lấn át bốn lớp hợp lệ.
- Chọn epoch bằng validation; chọn ngưỡng theo mục tiêu FAR thực nghiệm tối đa
  1% riêng từng nguồn âm validation. Ngưỡng được chọn là **0,95**, margin **0,90**.
  Validation camera giữ đúng/chấp nhận 78/80; hai mẫu đúng bị từ chối.

Ảnh tổng hợp là xấp xỉ miền nét camera, **không phải dữ liệu UNKNOWN camera
thật**. Dữ liệu gốc, manifest gốc và nhật ký live không bị sửa. Sáu ảnh camera
được báo lỗi không vào train hoặc phép tính chọn ngưỡng; chúng là kiểm tra hồi
quy. Tuy nhiên, việc quan sát các lỗi đó đã ảnh hưởng thiết kế mẫu âm và chính
sách ưu tiên từ chối, nên không coi chúng là tập kiểm tra độc lập.

## Kết quả đã đo

| Phép kiểm tra | Bản cũ | Bản mới | Phạm vi |
|---|---:|---:|---|
| Sáu mẫu ngoài nhóm người dùng báo bị chấp nhận nhầm | 6/6 | 0/6 | Hồi quy trên mẫu đã biết |
| UNKNOWN public test cũ bị chấp nhận nhầm | 8/100 | 3/100 | Ảnh Kaggle, không phải camera |
| Chữ đúng camera test cũ được chấp nhận đúng | 80/80 | 80/80 | Cùng người/buổi với development data |
| Chữ đúng public test cũ được chấp nhận đúng | 348/400 | 332/400 | Bản mới từ chối nhiều hơn |
| Hình tổng hợp của tám nhóm mới bị chấp nhận nhầm | 118/320 | 11/320 | Stress test tổng hợp, chưa dùng fit/ngưỡng |

Tám nhóm stress test gồm tam giác, chữ nhật, hình thoi, ngôi sao, xoắn ốc,
hai nét song song, dấu hỏi và zigzag kép; mỗi nhóm có 40 biến thể. Chúng không
có trong bộ sinh hình đã dùng lúc huấn luyện. Không khẳng định mọi hình dạng
thị giác tương tự đều vắng mặt trong public dataset. Checkpoint và ngưỡng đã
được cố định trước khi chạy phép thử này, không điều chỉnh theo kết quả của nó.

**11 lỗi stress test còn lại đều là xoắn ốc được nhận thành G** (11/40 hình
xoắn ốc). Không đưa các lỗi đó trở lại train trong bản v2 này. Kết quả này cho
thấy cải thiện vượt sáu lỗi báo ban đầu, đồng thời cho thấy bộ từ chối vẫn có
điểm yếu rõ ràng. FAR 1% trên validation không bảo đảm FAR 1% trên camera;
ngay UNKNOWN public test vẫn còn 3% bị chấp nhận nhầm.

Chưa có tập UNKNOWN camera thật, đa dạng, gán nhãn đầy đủ và tách buổi để đo
độ tin cậy vận hành. Các lần live chưa có nhãn thật không được dùng để tính
độ chính xác. Bước kiểm chứng tiếp theo là một buổi camera mới có cả chữ đúng
và các nhóm ngoài tập, giữ nguyên checkpoint/ngưỡng trong suốt buổi thử.

## Giao diện và đầu ra

`label` giữ top-1 gốc để phân tích lỗi. `decision_label` là kết quả sau ngưỡng:
chỉ là S/G/R/T nếu được chấp nhận, còn lại là UNKNOWN; `command_candidate=None`
khi từ chối. Giao diện hiển thị quyết định cuối ở chữ lớn và top-1 gốc/điểm ở
dòng chi tiết, không thay xác suất UNKNOWN trong softmax bằng giá trị giả.

“Đủ điểm quỹ đạo” chỉ cho biết có đủ dữ liệu nét, không có nghĩa là nét đó đúng
chữ. S/G và một số cách viết R/T có thể dùng một nét, nên không chặn theo số
nét đơn thuần. SPI vẫn tắt; `deployment_confirmed=false`.

## Tệp và tái chạy

- Model: `models/experiments/unknown_exposure/classifier.pt`, calibration cùng thư mục.
- Nguồn âm dẫn xuất: `data/experiments/unknown_exposure/`, có parent ID/hash/split.
- Báo cáo train: `reports/experiments/unknown_exposure/training_report.json`.
- Hồi quy và test cũ: `reports/experiments/unknown_exposure/evaluation.json`.
- Stress test: `reports/experiments/unknown_exposure/stress_unseen_families/report.json`;
  `examples.png` hiển thị các mẫu mới vẫn nhận sai.
- Mã: `airwrite/unknown_data.py`, `tools/train_unknown_exposure.py`,
  `tools/evaluate_unknown_candidate.py`, `tools/stress_unknown_families.py`.
- Kiểm tra phần mềm: **96/96 test**, bao gồm bảo vệ live-eval, lineage/split,
  ngưỡng theo từng nguồn và bảo đảm từ chối không tạo command candidate.

Train lại trên máy hiện tại từ thư mục repository (Python environment đã cài):

```powershell
python tools/train_unknown_exposure.py --cache-dir ../../work/training-cache
python tools/evaluate_unknown_candidate.py
python tools/stress_unknown_families.py
```

Lệnh train dùng cache backbone gốc đã tạo trong Engine 2 trên máy này; nếu
chuyển máy, cần tạo cache bằng `airwrite.train_engine` trước. Không thay bộ
train/validation gốc bằng live-eval. Muốn quay về cấu hình trước, dùng snapshot
`reports/experiments/unknown_exposure/previous_recognition_config.json`.

Tham khảo phương pháp dùng dữ liệu âm bổ trợ: [Deep Anomaly Detection with
Outlier Exposure](https://arxiv.org/abs/1812.04606). Đây không phải chứng nhận
chất lượng cho checkpoint cụ thể của dự án; các con số ở trên đến từ báo cáo chạy.
