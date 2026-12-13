# Clone từ GitHub và chuẩn bị thử phần cứng

Repository private chứa toàn bộ mã Python/web, cấu hình tham chiếu, kiểm thử,
tools dữ liệu/huấn luyện, một checkpoint UNKNOWN v5 cá nhân hóa và calibration tương ứng.
Đây là model duy nhất được nạp; bản 100 mẫu và baseline cũ không được đẩy lên GitHub.
Không cần train lại để mở web và thử nhận dạng trên PC.

Dữ liệu camera/Kaggle, `data/live_eval`, cache huấn luyện, môi trường Python,
SQLite/log và ảnh báo cáo không được đưa vào Git. Bộ dữ liệu đã thu vẫn nằm
trên máy gốc. Các số liệu lịch sử trong tài liệu thuộc lần chạy với dữ liệu
đó; clone repository không tự tạo lại các mẫu hoặc kết quả đánh giá.
Các ví dụ ảnh trong `examples/` cũng chỉ có ở bản workspace gốc; có thể tạo
ví dụ tổng hợp bằng `python -m airwrite.collection.demo --output examples/my_demo`.

## Chạy PC sau khi clone

Cần Python 3.11 và Git. Clone URL của repository private bằng tài khoản được
cấp quyền, rồi mở terminal tại thư mục `airwrite-ai-spi`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[vision,ml,dev]"
.\.venv\Scripts\python.exe tools/download_hand_model.py
.\.venv\Scripts\python.exe tools/verify_model_assets.py
.\.venv\Scripts\python.exe -m airwrite.recognition_web --port 8766
```

Mở `http://127.0.0.1:8766/` bằng Chrome/Edge để dùng webcam. Sau khi đã cài,
`Start-Recognition.ps1` cũng chạy được với `.venv` này. Luồng viết dùng cử chỉ;
SPI trên web là **dry-run**, không mở bus/chân GPIO. Mã hiện tại là ví dụ chưa
được nhóm xác nhận. Dữ liệu thử mới sẽ lưu cục bộ và bị Git bỏ qua.

Hand Landmarker là asset pretrained được tải riêng từ Google bằng script
đã có; hash và URL nguồn nằm trong `models/assets_manifest.json`. Script
`verify_model_assets.py` dùng thư viện chuẩn, không cần import PyTorch, để
kiểm tra đủ bộ checkpoint/calibration và phát hiện tệp thay đổi. Với JSON,
manifest dùng SHA-256 sau chuẩn hóa CRLF thành LF để tương thích Windows/Linux;
checkpoint và Hand Landmarker được kiểm tra nguyên byte.

## Kiểm thử phần mềm không cần phần cứng

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m airwrite.spi_demo
```

Suite kiểm thử dùng dữ liệu tổng hợp/temp và fixture đã có, không cần bộ
camera gốc hoặc Kaggle. `tools/verify_spi_engine.py` là regression riêng trên
quỹ đạo đã thu, nên cần `data/raw` từ máy gốc; không dùng script đó làm bước
bắt buộc của một clone mới.

Nếu cần tái tạo bộ public, dùng `tools/download_public_data.py` rồi
`tools/prepare_public_data.py --help` để chuẩn bị đúng cấu hình. Tải/huấn luyện
là công việc riêng; không cần làm trước khi thử checkpoint có sẵn.

## Ranh giới trước khi bật Jetson/Bluepill

- Model Jetson, JetPack, pinmux và bus SPI của nhóm chưa chốt. Không có một
  bộ lệnh cài Torch/MediaPipe hoặc sơ đồ chân dùng chung cho mọi Jetson.
- Chuẩn bị Python theo JetPack và tài liệu đúng board. Kiểm tra model trước
  bằng `tools/verify_model_assets.py`, sau đó kiểm tra inference thực tế.
- Thống nhất bảng mã S/G/R/T, STOP và heartbeat với thành viên làm động cơ;
  các cờ confirmed hiện giữ false. Không đổi cờ chỉ để bỏ qua nghiệm thu.
- Tích hợp provider xác thực của nhóm. Webcam local không thay cho xác thực.
- Giao thức và yêu cầu nhận hai byte/NSS/watchdog nằm trong
  [Engine 4](engine-4-spi.md). Đo SCK/MOSI/NSS khi chưa nối động cơ trước.

**Chưa có firmware Bluepill trong phiên bản này.** Bước kế tiếp của bạn là
viết SPI Slave nhận/giải mã và xuất callback lệnh. Thành viên khác làm PWM,
driver và động cơ. Test Python/dry-run không chứng minh tín hiệu vật lý hoặc
firmware đã hoạt động.

## Làm việc nhóm

Chủ repo thêm tài khoản GitHub của thành viên bằng quyền phù hợp trong phần
collaborators; repo private không tự cho phép nhóm truy cập. Mỗi người tạo
nhánh cho phần việc của mình, commit code và mở pull request để ghép vào main.
Không commit token, mật khẩu, URL RTSP có thông tin đăng nhập, dữ liệu khuôn
mặt hoặc camera cá nhân. Cấu hình riêng của máy đặt ở `config/local.json`
(đã được ignore), giữ bản tham chiếu làm hợp đồng chung.
