# AirWrite AI → SPI — v0.10.0 / Mở rộng nét S/G cá nhân

Phạm vi đã chốt: **thu dữ liệu → huấn luyện → nhận dạng → xuất SPI**.
Model chạy trên Jetson; vi xử lý nhận lệnh hai byte. Repository này không có
firmware STM32. Module khuôn mặt/person tracking được tích hợp từ nhóm.

Bạn đã chọn **S/G/R/T + UNKNOWN**. UNKNOWN là đầu ra từ chối trên Jetson, không
phải lệnh mới gửi xuống vi xử lý. Dữ liệu ngoài bốn chữ chỉ phục vụ học từ chối.

## Bản GitHub — chạy trên máy mới

Repo chứa code, cấu hình, kiểm thử và checkpoint để thử nhận dạng ngay; dữ
liệu camera/Kaggle, môi trường Python và log giữ trên máy gốc. Hand Landmarker
tải riêng từ Google bằng `tools/download_hand_model.py`. Xem
[hướng dẫn clone và chuẩn bị phần cứng](docs/github-hardware.md) để cài đủ
`vision,ml,dev`, kiểm tra hash model và chạy web mà không cần train lại.
Chưa có firmware Bluepill; phần đó là bước VXL tiếp theo.

## Thử nhận dạng bằng camera — Engine 3

Chạy `Start-Recognition.ps1`, mở **http://127.0.0.1:8766/** bằng Chrome/Edge.
Camera tự mở; giơ riêng ngón trỏ và giữ yên 0,65 giây để bắt đầu, chụm cái–trỏ nhấc bút,
nắm tay nhận dạng, mở tay sang chữ tiếp khi xem kết quả, dấu V hủy nét/chữ đang xem.
Chỉ chạy **UNKNOWN v5 · S/G học mở rộng**; nhãn thật nhập sau dự đoán bằng cách trỏ giữ ô
trên camera. Không dùng nút hoặc phím trong luồng viết.
Kết quả mới lưu riêng ở `data/live_eval`, có thể xuất ZIP, không vào tập train.
Hướng dẫn và giới hạn: [Engine 3](docs/engine-3.md). Trang này đã nối **SPI mô phỏng**,
chưa phát ra chân phần cứng. Xem [Engine 4 — SPI](docs/engine-4-spi.md).

## Engine 4 — xem byte từ lần viết mới

Khối **Lệnh SPI** trên trang camera nhận kết quả model chính, ánh xạ S/G/R/T
thành đúng hai byte và chặn gửi lặp theo sample ID, kể cả sau khi khởi động lại.
UNKNOWN không có mã chữ. Worker riêng xử lý heartbeat và STOP khi context hết
hạn, mất tay/camera, đổi người, hủy nét hoặc lỗi phát. Việc gán nhãn thật không
tạo lệnh. Mã trong `config/reference.json` vẫn là **ví dụ**,
không phải bảng mã chính thức của nhóm. Không có GPIO/SPI vật lý nào được mở
bởi trang web này.

Demo độc lập camera/model: `python -m airwrite.spi_demo --output reports/spi/demo.json`.
Giao thức hai byte, log SQLite, adapter xác thực và hướng dẫn bàn giao cho
Bluepill nằm trong [Engine 4](docs/engine-4-spi.md). Phần Bluepill nhận/giải mã
là bước VXL tiếp theo; phần PWM/driver/động cơ giao cho thành viên khác.

v0.8 thêm nhận cử chỉ từ landmark 3D, giữ liền nét qua mất tracking/pose chập
chờn rất ngắn có giới hạn. Chấm vàng là chờ; nhãn **ĐANG GHI NÉT** và chấm xanh
mới là đang ghi. Chi tiết và kiểm tra: [Sửa bắt đầu và đứt nét](docs/tracking-v08.md).

v0.8.1 bổ sung nhận bàn tay mở từ độ duỗi cả chuỗi xương ngón, dung sai chập
chờn điều khiển và V hủy ở REVIEW. Mở tay 0,8 giây/V 0,7 giây được tính ngay
sau khi có kết quả, không cộng thêm khoảng chờ 1,2 giây phía trước.

Model chính học 22 nét S/G được xác nhận cùng mạng S/G/OTHER cân bằng nguồn.
Mẫu S mới nhất giữ ngoài train đã được chấp nhận; camera + nét thưa ở
validation tăng từ 160/240 lên 215/240. Sáu hình lạ đã báo và 560 hình
hồi quy đều bị từ chối. Đây là kiểm tra hữu hạn, chưa bảo đảm cho mọi
lần viết mới. Chi tiết và đánh đổi: [UNKNOWN v5](docs/personalized-v5.md).
[UNKNOWN v2](docs/unknown-v2.md) được giữ làm lịch sử phát triển.

## Mở web thu ngay trên máy

Web dùng chính lõi ghi nét/lưu dataset của collector, nhận camera từ trình duyệt.

```powershell
.\Start-Web.ps1
```

Mở `http://127.0.0.1:8765` bằng Chrome/Edge. Điền người viết và buổi, bấm **Áp dụng
phiên**, chọn lớp rồi **Bật camera** và cho phép camera. Space bắt đầu/nhấc bút/
vẽ tiếp, Enter xem lại, Y lưu, R bỏ. Trình duyệt không lấy microphone.
Mẫu lưu cùng `data/raw/`, dùng được với audit/split/train hiện có.

Nếu máy chủ đang được giữ bởi phiên Codex hiện tại thì chỉ cần mở URL; không
chạy thêm máy chủ cùng cổng. Ctrl-C trong phiên máy chủ sẽ dừng web. Khi Codex
không còn giữ phiên đó, dùng Start-Web.ps1 để khởi động lại.

Video được xử lý qua loopback localhost; không có dịch vụ cloud hoặc CDN trong
giao diện. Chế độ gương lật cả ảnh xử lý và ảnh xem để quỹ đạo khớp hình nhìn thấy.
Chỉ một tab được gửi camera tại một thời điểm để tránh trộn nguồn giữa hai tab.

## Trạng thái các engine

| Engine | Trạng thái ở bản này |
|---|---|
| 1. Thu dữ liệu | Đã nâng cấp: máy trạng thái, review, lưu cặp PNG/JSON và audit |
| 2. Huấn luyện | Đã train MobileNetV3-Small bằng bộ chốt 400 air + 5.000 public; có checkpoint, ngưỡng và báo cáo |
| 3. Nhận dạng | Webcam chỉ nạp checkpoint chính cá nhân hóa v5; có feedback sau dự đoán và đánh giá riêng; chờ provider nhóm |
| 4. SPI | Đã nối camera → model chính → dry-run; có chống phát lại, worker STOP/heartbeat, log và transport Linux; chờ mã chính thức/Jetson/provider thật để nghiệm thu vật lý |

**Thu dữ liệu bằng Engine 1, thử model bằng Engine 3 ở trên.** Lệnh collector là
`python -m airwrite.collection.cli`; `airwrite.run --collect` là collector cũ
được giữ để tương thích, chưa có bước review nên không dùng để thu dataset mới.

## Engine 2 đã huấn luyện

Model chính: `models/experiments/personalized_v5/classifier.pt`;
ngưỡng: `models/experiments/personalized_v5/calibration.json` — score 0,95,
margin 0,90 và lớp từ chối hỗ trợ. Chi tiết: [UNKNOWN v5](docs/personalized-v5.md). Không có model 100 mẫu
hoặc model đối chiếu trong bản GitHub/chế độ chạy hiện tại.

Các số liệu baseline dưới đây là lịch sử Engine 2 trước UNKNOWN v2; trọng số
baseline không được đưa lên GitHub. Không dùng chúng thay cho kết quả model chính.
Thứ tự lớp S/G/R/T/UNKNOWN; 1.522.981 tham số, checkpoint khoảng 6,2 MB.

- Chia tập development: 4.240 train, 580 validation, 580 test.
- Mỗi lớp biết trước: 70% xác suất lấy mẫu air, 30% public; năm lớp có trọng số ngang nhau.
- Tổng xác suất lấy mẫu: 56% air, 44% public do UNKNOWN chỉ có public.
- Camera test: đúng và chấp nhận 80/80 mẫu. Mixed test accuracy: 91,72%.
- UNKNOWN test public: 8/100 vẫn bị chấp nhận sau ngưỡng; chưa đạt mục tiêu 2% ngoài validation.
- Dữ liệu air chỉ có một metadata writer/session; không suy ra độ chính xác cho người/buổi mới.

Chi tiết: [Engine 2 và kết quả](docs/engine-2.md). Chạy thử một ảnh đã thu:

```powershell
python -m airwrite.infer_image examples/engine2/sample_S.png
```

Lệnh này chỉ phân loại ảnh PNG, không mở camera hoặc gửi SPI.

## Dữ liệu public đã tải sẵn

`data/public/kaggle_az/` có **5.000 PNG và 5.000 JSON**:

| Nhãn | Số ảnh |
|---|---:|
| S | 1.000 |
| G | 1.000 |
| R | 1.000 |
| T | 1.000 |
| UNKNOWN | 1.000 |

Nguồn: [Sachin Patel — A–Z Handwritten Alphabets](https://www.kaggle.com/datasets/sachinpatel21/az-handwritten-alphabets-in-csv-format),
version 5. Metadata Kaggle trả license “CC0: Public Domain”; snapshot nguồn,
hash archive, số dòng và số lượng từng chữ gốc được lưu trong thư mục dataset.
UNKNOWN có 45–46 ảnh mỗi chữ ngoài S/G/R/T. Chỉ đọc một CSV trong ZIP có hai
bản CSV trùng nhau; 5.000 ảnh kết quả đã loại trùng raster.

Ảnh được crop, giữ tỉ lệ và phóng vào vùng 176×176 trên canvas 224×224, nét sáng,
nền đen. Xem [contact sheet](data/public/kaggle_az/contact_sheet.png).
Dữ liệu public có trong các split development đã ghi ở Engine 2. Chất lượng
camera mới được đo riêng trong `data/live_eval`; cần nhiều người/buổi để đánh
giá khái quát hóa. Không cần tải lại ZIP nguồn để bắt đầu.

## Chạy trên máy hiện tại

Trong PowerShell tại thư mục repository:

```powershell
.\Start-Collector.ps1 -Writer member01 -Session day01 -Label S
```

Launcher ưu tiên `.venv`, sau đó dùng Python đã chuẩn bị ở workspace hiện tại
nếu còn đúng cấu trúc thư mục. Chạy `-Help` chỉ in hướng dẫn, không mở camera.
Nếu PowerShell đang chặn chạy script, dùng lệnh Python trực tiếp bên dưới theo
Python environment đã cài, thay vì đổi chính sách toàn máy.

```powershell
python -m airwrite.collection.cli --writer member01 --session day01 --label S
```

Máy hiện tại có Python riêng ở `../../work/toolchain/python/python.exe`; có thể
dùng đường dẫn đó thay `python` nếu chưa cài Python toàn hệ thống. Muốn chuyển
repository sang máy khác, tạo môi trường riêng theo hướng dẫn sau.

## Cài trên máy khác

Python 3.10/3.11 và webcam:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[vision,dev]"
python tools/download_hand_model.py
```

Collector không cần PyTorch hoặc SPI. Chỉ cài extra `ml` khi đến engine huấn luyện.
Không cài chồng opencv-python và opencv-contrib-python.

## Thao tác mặc định — điều khiển thu bằng phím

Đứng một người trong hình, để camera thấy rõ tay phải. Mô hình lấy đầu ngón trỏ.

| Phím | Tác dụng |
|---|---|
| SPACE | Bắt đầu; nhấc bút; tiếp tục nét mới |
| ENTER | Kết thúc chữ và chuyển sang xem lại |
| Y | Lưu mẫu đang xem nếu qua kiểm tra chất lượng |
| R hoặc C | Bỏ mẫu và làm lại |
| 1 / 2 / 3 / 4 / 5 | Chọn S / G / R / T / UNKNOWN khi đang READY |
| ESC hoặc Q | Thoát; mẫu chưa xác nhận không được lưu |

Ví dụ chữ T: SPACE → viết nét ngang → SPACE để nhấc bút → di chuyển về đầu nét
dọc → SPACE để tiếp tục → viết nét dọc → ENTER → xem canvas → Y.

Chọn chế độ cử chỉ nếu muốn thử điều khiển bằng tay:

```powershell
.\Start-Collector.ps1 -Writer member01 -Session day01 -Label S -Mode gesture
```

Mở tay 350 ms để chuẩn bị; giơ riêng trỏ giữ 350 ms để bắt đầu/vẽ; chụm cái-trỏ
để nhấc bút; nắm tay 600 ms để kết thúc. Vẫn dùng Y/R để xác nhận dữ liệu, giúp
không lưu nhầm mẫu. Ngưỡng tư thế cần thử bằng tay thật trước khi thu hàng loạt.

## Thu thêm 100 mẫu thật mỗi lớp

Gợi ý nhóm bốn người: mỗi người 25 lần cho S/G/R/T và 25 lần cho UNKNOWN →
500 mẫu thật. UNKNOWN là 100 mẫu tổng, gồm nhiều chữ khác và nét lỗi; không
phải 100 mẫu cho từng chữ còn lại. Mỗi mẫu là một lần viết hoàn chỉnh độc lập.

Giữ đúng writer ID của từng người và đổi session khi đổi buổi. Pipeline sau sẽ
tách theo writer/session trước augmentation; không chụp 100 frame của một lần
viết rồi coi là 100 mẫu. Train baseline cân bằng theo class/source để dữ liệu
tự thu không bị lấn át bởi số lượng public lớn hơn.

## Kiểm tra dữ liệu và mô phỏng không webcam

```powershell
python -m airwrite.collection.audit --data data/raw --output reports/air_audit.json
python tools/audit_public_data.py
python -m airwrite.collection.demo --output examples/my_demo
```

Demo dùng tọa độ giả lập, có cờ synthetic; không nhập demo vào dataset thật.
[Ảnh UI mẫu](examples/collector_demo/collector_preview.png) và
[schema/hợp đồng tích hợp](docs/engine-1.md) mô tả đầu ra để engine sau sử dụng.

Khi đã thu dữ liệu từ ít nhất ba người hoặc ba buổi độc lập có đủ năm lớp:

```powershell
python -m airwrite.split --by writer
```

Tool thêm `data/public/kaggle_az` vào train, giữ validation/test là dữ liệu air.
Chưa dùng kết quả baseline để công bố accuracy trước khi có tập kiểm tra thật.

Xem [kiểm tra bản giao](docs/verification.md) để biết phần đã chạy và giới hạn.
