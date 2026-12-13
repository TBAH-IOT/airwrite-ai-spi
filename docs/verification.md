# Kiểm tra bản v0.2 / Engine 1

## Bổ sung v0.3 — web localhost

Đã bổ sung adapter HTTP cục bộ, frontend camera getUserMedia, chọn phiên/lớp,
ghi nét, review và save qua cùng DatasetStore. Test bổ sung kiểm tra trạng thái
start/pen-up/resume, khóa profile/nhãn, save idempotent, giữ review khi tắt camera,
kiểm tra frame, khóa tab camera và kiểm tra Origin/Host cho API ghi.
Tổng suite sau bổ sung: **57 passed**. JavaScript đã qua `node --check`.
Web không có đường truyền SPI hoặc gọi model classifier.

Thử trình duyệt được thực hiện ở mức giao diện và kết nối; việc người dùng cấp
quyền camera rồi thu mẫu tay thật vẫn là bước nghiệm thu trên camera thực tế.

Ngày 10/12/2026. Phạm vi đã chốt là AI tới SPI; bản này tập trung nâng cấp
collector và chuẩn bị dataset. Không có firmware trong gói v0.2.

## Engine thu dữ liệu

Core và adapter có các kiểm tra cho: ghi một/nhiều nét, nhấc bút, không nối qua
mất tracking, thời gian/frame cũ, ID thay đổi, quyền bị thu hồi, thay độ phân giải,
điểm nhảy, giới hạn độ dài, chất lượng nét, preview đóng băng, xác nhận lưu duy
nhất, không đổi nhãn giữa mẫu, lưu lỗi giữ preview và rollback PNG chưa commit.

Kiểm tra storage/audit gồm UUID không bị ghi đè hoặc lưu lại sang lớp khác,
hash PNG, cặp file hỏng/orphan, metadata, người/buổi và split nguồn public chỉ
vào train. Test renderer xác nhận chữ public nhỏ được phóng lên vùng chữ của
canvas 224×224 thay vì để nguyên kích thước 28×28.

Tổng kiểm thử Python ở bản release: **52 passed**. Các kiểm thử baseline AI/SPI
từ v0.1 được giữ cùng các kiểm thử mới của collector. Toàn bộ file Python đã
qua compileall.

Demo tọa độ tổng hợp đã đi qua core → nhiều stroke → REVIEW → lưu PNG/JSON →
audit, tạo đúng một mẫu T hợp lệ có synthetic=true. Ảnh UI 1280×800 đã được
render và xem kiểm tra bố cục; không phải ảnh tay thật hoặc phép đo độ chính xác.

Collector headless đã nạp Hand Landmarker, chạy trên video fixture trống và
thoát bình thường, không ghi mẫu khi chưa được xác nhận. Launcher PowerShell
đã được kiểm tra bằng -Help, không mở webcam thật.

## Dữ liệu public

- Đã tải ZIP gốc version 5 qua public Kaggle endpoint: 193.643.888 byte.
- ZIP có hai CSV cùng nội dung; chỉ đọc CSV cấp gốc để không nhân đôi dữ liệu.
- Đã đọc 372.451 dòng dữ liệu số hợp lệ và lấy mẫu reservoir với seed=42.
- Đã chuẩn bị 1.000 mẫu mỗi lớp S/G/R/T/UNKNOWN: tổng 5.000 mẫu thật từ nguồn public.
- UNKNOWN được lấy cân bằng từ 22 chữ ngoài bốn chữ mục tiêu.
- Đã kiểm tra toàn bộ 5.000 PNG, hash file/raster, sidecar, manifest, nhãn nguồn,
  kích thước/mode, scale của chữ và tính duy nhất: **0 lỗi**, 5.000 raster duy nhất.
- Contact sheet sau chuẩn hóa đã được xem: chữ đúng chiều, đúng nền sáng/tối,
  giữ tỉ lệ và được phóng vào canvas như dự kiến.

Kết quả chi tiết: `reports/public_audit.json` và
`data/public/kaggle_az/dataset_report.json`. Kiểm tra tự động không chứng minh
mọi nhãn của nguồn gốc đều đúng; nguồn public có thể chứa nét chữ khó/không điển hình.

## Chưa được kiểm chứng trên hệ thống thật

Chưa thu webcam của người dùng, chưa hiệu chỉnh ngưỡng động tác với tay thật,
chưa tích hợp provider khuôn mặt/person tracking, chưa train/đánh giá trên tập
quỹ đạo của nhóm, chưa thử Jetson/RTSP hoặc đo tín hiệu SPI ngoài chân.

Độ chính xác và mức cải thiện khi thêm 100 mẫu tự thu mỗi lớp phải đo bằng test
độc lập. 500 mẫu tự thu trong kế hoạch là số dự kiến, chưa có trong bản giao.

Môi trường PC kiểm tra: Python 3.11.9, numpy 2.4.6, Pillow 12.3.0,
MediaPipe 1.3.0, cv2 5.1.0, pytest 9.2.0. Các test model baseline dùng
torch 2.5.1+cpu và torchvision 0.20.1+cpu. Đây không phải lockfile cho Jetson.
