# Engine 1 — hợp đồng kỹ thuật và nghiệm thu

## Đầu vào và ranh giới

Collector dùng camera/webcam hoặc RTSP, lấy đầu ngón trỏ tay phải qua MediaPipe.
Ở giai đoạn thu, chỉ một người viết trong vùng nhìn; hai tay phải đủ confidence
cùng xuất hiện làm lựa chọn nhập nhằng và bị bỏ qua. Đây chưa phải giải pháp
nhận diện danh tính nhiều người. Engine nhận dạng sau sẽ dùng track_id/bbox/pose
của module nhóm để kiểm tra người sở hữu tay.

Core không mở camera, không biết model chữ và không nhập module SPI. Adapter
camera chuyển dữ liệu thành Observation; phím hoặc cử chỉ gọi cùng API ghi nét.

```python
from airwrite.collection import DrawingRecorder, Observation

recorder = DrawingRecorder(recorder_config)
recorder.observe(Observation(
    frame_id=42,
    captured_at=clock_capture,
    now=clock_now,
    frame_size=(1280,720),
    target_id='person-17',
    point=(x_pixel/720, y_pixel/720),
    authorized=True,
    owner_verified=True,
))
recorder.start(clock_now)
# Tiếp tục observe các frame mới; pen_up()/pen_down() cho từng nét.
candidate = recorder.finish(clock_now)
```

Hai clock là time.monotonic của cùng tiến trình. target_id phải ổn định trong một
lần viết; owner_verified do adapter quyết định. Chế độ local thu dữ liệu gắn ID
với writer đã nhập, không tuyên bố đã xác thực khuôn mặt.

## Máy trạng thái

```mermaid
stateDiagram-v2
 [*] --> READY
 READY --> DRAWING: fresh right hand + start
 DRAWING --> PEN_UP: lift pen
 PEN_UP --> DRAWING: resume
 DRAWING --> REVIEW: finish
 PEN_UP --> REVIEW: finish
 REVIEW --> READY: save accepted sample
 REVIEW --> READY: discard
 DRAWING --> READY: identity/revoke/timeout/cancel
 PEN_UP --> READY: identity/revoke/timeout/cancel
```

- Frame ID phải tăng, clock không lùi. Sai thứ tự hủy mẫu.
- Đổi target, mất quyền hoặc đổi kích thước frame hủy mẫu đang ghi.
- Điểm không có/không rõ owner làm ngắt nét. Mất tay 500 ms hủy mẫu.
- Tuổi frame sau decode tối đa 250 ms; điểm cũ không được ghi.
- Một mẫu tối đa 10 giây. Điểm nhảy quá 0,15 đơn vị chiều cao ảnh bị bỏ và nhấc bút.
- REVIEW giữ nguyên candidate để xem lại. Frame mới không kéo dài nét đã kết thúc.
- Chỉ Y mới ghi dataset; giữ ENTER hoặc nắm tay không lưu lặp.

Giới hạn tuổi frame là sau decode. Backlog trước decode cần đo/giảm theo camera;
không thể suy ra tuổi ảnh thực chỉ từ clock của máy xử lý.

## Tiền xử lý dùng chung

Điểm ảnh chuyển về đơn vị chiều cao khung: x=x_pixel/H, y=y_pixel/H. Như vậy
video 16:9 không làm chữ bị ép ngang. Các nét được tách riêng; không nối qua
nhấc bút hoặc mất tracking. Dùng EMA alpha 0,45 để giảm rung khi ghi; lưu cả
điểm thô với t tương đối và điểm sau lọc.

Canvas: L grayscale 224×224, nền 0, nét 255, giữ tỉ lệ, vùng chữ 176×176 và nét
rộng khoảng 7 px. Renderer dùng chung với inference baseline, version
`white-stroke-black-v1`. Khi thay renderer cần version mới và đánh giá/train lại.

Quality gate trước lưu: ít nhất 12 điểm, thời gian 250 ms, độ trải 0,04 và tổng
đường đi 0,08 theo đơn vị chiều cao. Đây là ngưỡng ban đầu, không xác định chữ
có đúng nhãn hay không. Người thu vẫn phải xem ảnh trước khi Y.

## Schema mẫu

Mỗi lần viết tạo `data/raw/<CLASS>/<UUID>.png` và `.json`:

| Trường | Ý nghĩa |
|---|---|
| schema_version=2 | Schema collector mới |
| id, label | UUID và nhãn người thu chọn |
| writer, session | ID người và buổi phục vụ split độc lập |
| source=air, synthetic | Phân biệt dữ liệu thật với fixture |
| track_id, frame_size | Người mục tiêu và kích thước khung lúc ghi |
| strokes | Các nét đã lọc, tọa độ x/y |
| raw_strokes_x_y_t | Điểm thô và thời gian tương đối của từng điểm |
| duration, quality | Thời gian và thống kê kiểm tra |
| render_version | Hợp đồng ảnh với engine train/inference |
| image.sha256 | Hash ảnh để phát hiện cặp dữ liệu không khớp |
| provenance | Chế độ thu, mirror, ROI, hash config/model keypoint |

Không đưa URL RTSP chứa mật khẩu vào provenance. Collector không lưu video hoặc
ảnh khuôn mặt vào dataset; PNG chỉ chứa nét chữ.

## Tính toàn vẹn khi ghi

Mỗi UUID có reservation độc quyền ở dataset root. Ghi temp và fsync, cài PNG,
sau đó cài JSON làm dấu hoàn tất. Không ghi đè UUID đã tồn tại kể cả khác class.
Nếu ghi JSON lỗi trong tiến trình, PNG vừa cài được rollback; REVIEW vẫn giữ
để người dùng thử lưu lại. Mất điện có thể để orphan PNG hoặc temp/lock; audit
phát hiện và không coi orphan là mẫu hoàn tất. Đây không phải transaction hai
file được bảo đảm nguyên tử trên mọi filesystem.

Audit kiểm tra PNG/JSON, schema, mode/kích thước ảnh, SHA-256, số điểm, khoảng
tọa độ, thời gian và điểm thô. Ảnh trùng cùng lớp được cảnh báo; ảnh giống nhau
nhưng gán hai lớp là lỗi. Số đếm UI là số cặp đã lưu của phiên; dùng audit để
kiểm tra tính hợp lệ toàn dataset trước huấn luyện.

## Thử bằng webcam trước khi thu hàng loạt

1. Giơ tay phải: marker bám đầu trỏ đúng vị trí; thử mirror nếu camera bị lật.
2. Vẽ T/R nhiều nét: không có đường chéo nối giữa hai nét.
3. ENTER rồi tiếp tục cử động: ảnh review giữ nguyên.
4. Giữ Y: chỉ có một cặp PNG/JSON cho mẫu đó.
5. R/C: không có file mẫu bị bỏ xuất hiện trong data/raw.
6. Che tay ngắn: nét được ngắt; che trên 500 ms: mẫu bị hủy.
7. Có hai tay phải trong hình: không tự chọn tay có confidence cao hơn.
8. Kiểm tra một vài PNG rồi mới thu 25 mẫu/người/lớp.

Phần webcam thật và ngưỡng động tác cần người dùng kiểm tra; bản giao đã kiểm
tra core, lưu file, renderer, mô phỏng và nạp model trên video fixture.
