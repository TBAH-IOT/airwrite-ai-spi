# Engine 3 / v0.10.0 — chỉ chạy model chính, nối SPI mô phỏng

**Bản hiện tại chỉ nạp UNKNOWN v5 cá nhân hóa.** Xem [cách học và giới hạn](personalized-v5.md).
Model 100 mẫu và baseline đối chiếu không
nằm trong bản GitHub. Các mô tả/kết quả so sánh hai model bên dưới được giữ
làm lịch sử phát triển; giao diện hiện tại chỉ có một cột model chính.

Hai checkpoint MobileNetV3-Small đã được nối với bộ ghi nét Engine 1. Hai model
đọc cùng ảnh chữ; nhãn thật chỉ được nhập sau dự đoán. Đây là trang thử một
người bằng webcam máy tính, chưa tích hợp RTSP, face/person provider hoặc SPI
vật lý. Đã có SPI mô phỏng ở v0.9.0.

## Mở trang thử

Tại thư mục repository, chạy `Start-Recognition.ps1`, rồi mở
**http://127.0.0.1:8766/** bằng Chrome/Edge. Nếu server đang chạy trong phiên
Codex, chỉ cần mở URL. Tắt camera ở trang thu cũ cổng 8765 nếu camera báo bận.
Giữ terminal chạy; Ctrl-C dừng server. Nếu PowerShell chặn script:

```powershell
..\..\work\toolchain\python\python.exe -m airwrite.recognition_web --port 8766
```

Trên máy khác: tạo Python 3.10/3.11 environment; cài `pip install -e ".[vision,ml]"`;
chép checkpoint/calibration ghi trong config và `models/hand_landmarker.task`;
chạy `python -m airwrite.recognition_web`. Máy hiện tại đã có đủ các model.

## Một lần thử

Camera tự mở khi vào trang. Cho phép camera nếu trình duyệt hỏi; nếu tự mở
không thành công thì trang hiện nút thử lại. Quyền camera thuộc trình duyệt,
còn toàn bộ thao tác viết/xem kết quả không cần phím hoặc nút bấm.

| Cử chỉ tay phải | Tác dụng |
|---|---|
| Giơ riêng ngón trỏ, giữ yên ở đầu nét 0,65 giây | Bắt đầu trực tiếp, không cần mở tay trước |
| Mở bàn tay, giữ 0,4 giây | Chuẩn bị chữ đầu hoặc sau khi hủy |
| Giơ riêng ngón trỏ, giữ ở đầu nét 0,35 giây | Bắt đầu ghi, sau đó di chuyển để viết |
| Chụm ngón cái–trỏ, ba ngón còn lại mở | Nhấc bút để chuyển vị trí, không tạo đường nối |
| Giơ riêng ngón trỏ trở lại, giữ 0,12 giây | Vẽ tiếp nét mới |
| Nắm cả bàn tay, giữ 0,6 giây | Kết thúc chữ, tự nhận dạng và lưu nhật ký |
| Dấu V, giữ 0,7 giây khi đang viết hoặc xem kết quả | Hủy chữ hiện tại, giữ trỏ để viết lại |
| Mở bàn tay, giữ 0,8 giây khi xem kết quả | Sang chữ tiếp; giơ trỏ để bắt đầu |

Mở tay/V có hiệu lực ngay khi đủ thời gian giữ sau khi có kết quả. Phần trỏ
gán nhãn có khoảng đệm 1,2 giây. Thanh
tiến độ trên giao diện cho biết thời gian giữ đã đủ chưa. Tối đa 10 giây/chữ.
Mất tay quá lâu sẽ hủy nét; giữ yên trỏ để bắt đầu lại. Không giữ thời gian
qua frame cũ, mất tay, người khác hoặc khoảng cách frame trên 250 ms. Pose OTHER
rất ngắn có khoảng đệm khi giữ trỏ; không tự ghi điểm của frame pose chưa rõ.
Nối tracking ngắn có giới hạn được mô tả ở [v0.8](tracking-v08.md). Nhãn xanh
**ĐANG GHI NÉT** xác nhận hệ thống đã bắt đầu, thay vì chỉ nhìn chấm đầu ngón.

Sau nhận dạng, năm ô S/G/R/T/KHÁC xuất hiện ở cuối hình camera. **Giơ riêng
ngón trỏ vào ô chữ thực sự định viết, giữ 1 giây** để gán nhãn đánh giá. Định
viết S nhưng model đoán G thì chọn S. Không chuyển sang UNKNOWN chỉ vì model
đoán sai. Có thể trỏ giữ ô khác để sửa; không tăng số lần thử. Có thể mở tay
sang chữ tiếp để bỏ qua nhãn; lần đó chưa tính độ chính xác. Nhãn không bao
giờ được tự lấy từ dự đoán để chấm điểm chính model.

Các nút/phím ghi nét đã được bỏ; backend cũng từ chối start/pen/finish/next/
discard thủ công. Thiết lập camera, người/buổi và tải ZIP vẫn là phần quản trị
trang. Khi đang có chữ hoặc kết quả, không đổi người/buổi; mở tay sang chữ tiếp
để trở về trạng thái sẵn sàng.

## Model và điều kiện chấp nhận

| Bản | Checkpoint | Ngưỡng điểm / khoảng cách top-2 |
|---|---|---|
| UNKNOWN v2 — bản chính | `models/experiments/unknown_exposure/classifier.pt` | 0,95 / 0,90 |
| Model cũ — đối chiếu | `models/classifier.pt` | 0,67 / 0,30 |

Bản v2 bổ sung mẫu âm dạng nét. Xem [UNKNOWN v2](unknown-v2.md) để đọc số liệu
hồi quy, stress test và các lỗi còn lại; chưa kết luận UNKNOWN tổng quát đã tốt.

Hai bản dùng ngưỡng chọn riêng từ validation. Tỷ lệ chấp nhận phụ thuộc cả
model và ngưỡng. Giao diện có thêm top-1 đúng để tách kết quả phân loại thô
khỏi quyết định sau ngưỡng. Đây là đối chiếu hai bản hiện có; chưa phải thí
nghiệm cô lập mọi yếu tố huấn luyện để kết luận nhân quả về Kaggle.

Ảnh review là đúng ảnh máy chủ đưa vào model: `airwrite.images.render`, 224×224,
nét trắng rộng 7, nền đen, giữ tỉ lệ fit vùng 176×176; transform khớp lúc train.
Model chỉ chạy khi kết thúc chữ. UNKNOWN, điểm dưới ngưỡng, top-2 quá sát hoặc
nét không đạt chất lượng đều bị từ chối. Điểm softmax không phải độ chính xác
đã đo trên camera mới. Thời gian trong card chỉ là thời gian phân loại model.
Hash checkpoint phải khớp calibration trước khi mở server.

## Lưu kết quả và đo độ chính xác

Mỗi lần hoàn thành tự lưu **một** cặp `data/live_eval/<UUID>.png` và `.json`.
Chỉ lưu ảnh nét chữ, không lưu video/khuôn mặt. JSON có người/buổi, quỹ đạo,
chất lượng, dự đoán cả hai model, ngưỡng, hash và nhãn thật nhập sau. Mẫu có
`split="live-eval"`, `training_eligible=false`; không sửa `data/raw`, public data
hoặc split manifest. Trang nhận dạng chặn thao tác lưu vào tập huấn luyện.

UUID/cache chống nhận dạng và ghi lặp khi polling/review. Feedback không vào
lời gọi model. Nút **Tải kết quả ZIP** xuất các PNG/JSON đúng người/buổi hiện
tại. Thống kê phục hồi từ JSON khi khởi động lại; nét đang viết dở trong RAM
không phục hồi. Buổi mới nên dùng tên `live02`, `live03`.

Chỉ lần đã gán nhãn vào mẫu số: S/G/R/T phải được chấp nhận đúng chữ; UNKNOWN
phải bị từ chối. Từ chối chữ hợp lệ vẫn tính là sai. Top-1 chỉ tính lần có
chạy model; nét lỗi chất lượng không chạy model nhưng vẫn là một quyết định
từ chối. Chưa có UNKNOWN đã gán nhãn thì tỷ lệ nhận nhầm UNKNOWN chưa được đo,
không hiển thị thành 0%.

Đợt đầu có thể thử 10 lần/chữ và 20 lần ngoài nhóm (A/B/C/E, nét lỗi có chủ
đích), viết xen kẽ. Làm thêm buổi khác để đo biến động thật. Nếu chỉnh model/
ngưỡng bằng các lần này, dùng một buổi mới chưa xem để đánh giá cuối.

## Mã nguồn và xác minh

- `airwrite/handsfree.py`: máy trạng thái cử chỉ, giữ ổn định, chuyển chữ và trỏ giữ nhãn.
- `airwrite/recognition.py`: phân loại cùng glyph, chặn đầu ra, kho đánh giá/ZIP.
- `airwrite/recognition_web.py`: nối recorder/model, chặn chọn nhãn trước.
- `airwrite/recognition_assets/`: giao diện camera/feedback/thống kê.
- `config/recognition.json`: hai model, thiết bị, cổng và thư mục log.
- `tests/test_recognition.py`: ngưỡng, chất lượng, cache, feedback, kho dữ liệu,
  adapter, HTTP/export. `tests/test_handsfree.py` kiểm tra chuỗi cử chỉ và frame
  camera xuyên qua review/feedback/chữ tiếp. Kiểm tra dữ liệu UNKNOWN ở
  `tests/test_unknown_exposure.py`; các trường hợp bắt đầu/nối nét ở
  `tests/test_tracking_continuity.py`; mở tay/V và chuỗi REVIEW ở
  `tests/test_palm_review_controls.py`. Toàn bộ suite đã qua **141/141 test**.

`reports/recognition_system_check.json` ghi kiểm tra checkpoint thật trên quỹ
đạo đã thu: raster khớp PNG đã lưu, cả hai model chạy, 400 PNG gốc không đổi.
Đó là kiểm tra tích hợp bằng mẫu cũ, không phải độ chính xác lần viết mới.
Đã kiểm tra cú pháp JavaScript, HTTP localhost và giao diện Chrome.

Server chỉ bind `127.0.0.1`; frame qua localhost, không dùng dịch vụ cloud.
Camera tiếp tục gửi frame khi REVIEW để nhận cử chỉ chuyển chữ và trỏ nhãn;
ảnh chữ/dự đoán đã hoàn thành được giữ nguyên trong giai đoạn đó.
Chỉ một tab giữ quyền ghi camera tại một thời điểm. Recorder giữ cơ chế hủy
khi mất tay quá 500 ms, đổi kích thước hoặc đổi mục tiêu; frame cũ không được
nối qua. Khoảng mất rất ngắn có thể nối với giới hạn thời gian/khoảng cách. Gán đúng
tay cho người đã xác thực trong khung nhiều người cần provider của nhóm.

`command_candidate` chỉ chứa S/G/R/T khi chấp nhận. Từ v0.9.0, model chính đã
nối với [Engine 4 — SPI mô phỏng](engine-4-spi.md), hiển thị hai byte và STOP/
heartbeat trên web. SPI thật cần mapping chính thức, provider và Jetson thật.
Giữ `deployment_confirmed=false` trong giai đoạn thử này.
