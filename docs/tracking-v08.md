# v0.8.1 — bắt đầu bằng ngón trỏ, mở tay và V theo trạng thái

Bản vá v0.8.1 sửa hai lỗi được báo tiếp: mở cả bàn tay nhưng dễ nhảy OTHER,
và V nhận đúng nhưng không có hành động ở REVIEW. Bàn tay mở có thể được xác
nhận thêm bằng độ duỗi chuỗi xương và độ vươn đầu ngón so với cổ tay, thay vì
phụ thuộc duy nhất góc khớp vượt 150 độ. Ngón chưa rõ không bị quy ngay thành
ngón nắm; chụm cái–trỏ có ưu tiên hơn mở tay, còn nắm tay rõ vẫn được phân biệt.

Trong lúc giữ lệnh, OTHER rất ngắn được dung sai tối đa 180 ms. Không thực
hiện lệnh trên frame OTHER; phải có frame nhận đúng cử chỉ quay lại. Mất tay,
đổi cử chỉ rõ, frame cũ hoặc thay người vẫn ngắt thời gian giữ như trước.

| Trạng thái | Mở tay | V |
|---|---|---|
| READY — chưa có chữ | Chuẩn bị nhanh | Báo chưa có chữ để hủy |
| Đang viết / nhấc bút | Nhấc bút | Giữ 0,7 giây hủy chữ đang viết |
| REVIEW — đang xem kết quả | Giữ 0,8 giây sang chữ tiếp | Giữ 0,7 giây bỏ chữ đang xem, trở lại READY |

Hai thao tác chuyển/hủy ở REVIEW tính thời gian ngay, bỏ khoảng chờ 1,2 giây
cộng thêm trước đó. Riêng trỏ chọn nhãn đánh giá vẫn có khoảng đệm ban đầu.
V ở REVIEW dọn chữ khỏi màn hình; nhật ký lần thử đã hoàn thành vẫn được giữ
và không chuyển vào train. Giữ V tiếp không phát lặp thao tác hủy.

Nếu khoảng frame lớn hơn 250 ms, không cộng dồn thời gian giữ; khi nhận được
tay hợp lệ, giao diện sẽ báo camera chậm/gián đoạn. Giữ tab camera ở phía trước
khi thử, đặc biệt nếu FPS tụt thấp do trình duyệt chạy nền. Không nới điều kiện
frame cũ để ép lệnh hoạt động trong tình huống đó.

Đã sửa hai vấn đề trong lớp thu quỹ đạo: bắt buộc mở bàn tay trước khi giơ
trỏ, và một frame cử chỉ không rõ/mất bàn tay đã làm tách nét ngay lập tức.
Checkpoint UNKNOWN v2 và ngưỡng nhận dạng không đổi trong bản này.

## Cách dùng

Đưa tay phải vào camera, giơ riêng ngón trỏ **giữ yên khoảng 0,65 giây** ở đầu
nét. Khi nhãn **ĐANG GHI NÉT** và chấm xanh xuất hiện, di chuyển để viết. Không
cần mở bàn tay trước. Chấm vàng/vòng tiến độ cho biết đang chờ bắt đầu; nếu
di chuyển quá khoảng 4% chiều cao hình khi đang chờ, thời gian giữ sẽ tính lại.

Mở bàn tay để chuẩn bị vẫn hoạt động như đường tắt: mở 0,4 giây, rồi giữ trỏ
0,35 giây. Chụm cái–trỏ hoặc mở tay trong lúc viết vẫn nhấc bút. Giơ trỏ lại
0,12 giây để vẽ tiếp nét mới; nắm tay 0,6 giây kết thúc; dấu V 0,7 giây hủy nét hoặc chữ đang xem;
mở tay khi xem kết quả để sang chữ tiếp. Xác nhận nhãn bằng trỏ giữ ô vẫn giữ.

## Thay đổi xử lý

- Dùng `hand_world_landmarks` 3D có sẵn trong kết quả MediaPipe để tính góc
  ngón tay; ảnh 2D vẫn dùng để lấy đầu ngón trỏ và vẽ. Nếu landmark 3D không
  hợp lệ thì dùng 2D. Ba ngón còn lại không cần cong hết ở góc nhìn ảnh để nhận
  tư thế trỏ. Không thêm model hoặc lần suy luận MediaPipe thứ hai.
- Cho phép bắt đầu trực tiếp bằng trỏ có thời gian giữ và bán kính giữ yên;
  cử chỉ OTHER rất ngắn không làm xóa ngay thời gian chuẩn bị. Chỉ bắt đầu
  trên frame trỏ rõ, có đủ mẫu quan sát, tay hợp lệ và frame mới.
- OTHER tối đa 180 ms khi đang viết: giữ mốc nét nhưng không ghi vị trí chưa
  rõ. Khi trỏ rõ trở lại, có thể nối ngắn theo giới hạn dưới đây.
- Mất bàn tay ngắn: giữ mốc tối đa 240 ms, chỉ nối lại khi đầu ngón quay về
  cách mốc tối đa 0,10 đơn vị chiều cao hình (48 pixel ở hình cao 480).
  Ở 13 FPS, có thể bao phủ 1–2 frame mất tạm thời nếu điều kiện vị trí đạt.
- Nối giữa hai điểm thực đã quan sát; không chèn điểm landmark giả. Nhật ký
  prediction có `capture_policy` và số `tracking_bridges` để truy vết.
- Nhấc bút/mở tay/nắm tay/dấu V rõ vẫn cắt nét ngay. Khoảng mất dài, nhảy xa,
  frame cũ, nhiều tay mơ hồ không được nối. Đổi mục tiêu, thu hồi xác thực,
  đổi kích thước hoặc thứ tự frame sai vẫn hủy theo recorder. Mất tay 500 ms
  hoặc quá thời gian chữ vẫn hủy cả chữ như trước.

Chính sách nối ngắn chỉ bật ở trang nhận dạng. Collector cũ mặc định vẫn tách
nét khi mất tracking; không sửa 400 ảnh đã thu hoặc các manifest huấn luyện.
Tọa độ vẫn là x_pixel/frame_height, y_pixel/frame_height; renderer/model giữ nguyên.

## Xác minh và giới hạn

**141/141 test** đã qua. Có kiểm tra trực tiếp chuỗi ở khoảng 13 FPS: giữ trỏ
bắt đầu từ trạng thái lạnh; giữ trỏ nhưng di chuyển không tự bắt đầu; OTHER
và mất tay 1–2 frame không thêm điểm giả hoặc tách nét; mất lâu/điểm nhảy xa/
tay mơ hồ/frame cũ không nối; các thao tác nhấc bút và thay đổi người vẫn tách
hoặc hủy đúng. Các test góc nhìn 3D bao phủ trỏ, mở tay, pinch, nắm và dấu V.

Đã chạy MediaPipe thật trên ba ảnh người dùng cung cấp: trỏ → DRAW, mở tay →
OPEN, dấu V → CANCEL. Các test dùng landmark tay dẫn xuất (không dùng ảnh
khuôn mặt), gồm biến thiên góc khớp và chuỗi camera đi qua REVIEW để chứng
minh hành động thật sự xảy ra. Báo cáo ở `reports/tracking_fix/control_pose_check.json`;
fixture ở `tests/fixtures/reported_hand_poses.json`. Không dùng các ảnh/fixture
này huấn luyện model chữ. Đây là kiểm tra ảnh và replay có kiểm soát; độ liền nét khi người dùng di chuyển thật vẫn cần
thử trực tiếp, không suy ra mọi điều kiện camera đều đã hết đứt nét.

Các thông số ở `config/recognition.json` → `handsfree`: `direct_start_hold_ms`,
`start_radius`, `pose_grace_ms`, `tracking_bridge_ms`, `tracking_bridge_distance`, `control_grace_ms`.
Chẩn đoán loopback `/api/status` có `tracking` (nguồn pose, thời gian xử lý,
khoảng frame), `gesture_control.input_gesture`, `ink_active`, `tracking_bridges`.
Không lưu frame video trong các trường chẩn đoán.
