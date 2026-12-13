# Engine 4 — Nhận dạng → hai byte SPI (v0.9.0)

Đã nối kết quả của model chính UNKNOWN v2 với bộ phát SPI mô phỏng trên web
camera. Có bộ phát Linux `spidev` và adapter provider cho luồng native. Chưa có
Jetson/Bluepill thật để đo tín hiệu; các mã và bus dưới đây đều là tham chiếu.
Không có firmware STM32 hoặc điều khiển PWM trong bước này.

## Chạy ngay trên PC

Chạy `Start-Recognition.ps1`, mở `http://127.0.0.1:8766/`. Tiếp tục viết bằng tay
như trước. Khối **Lệnh SPI** hiển thị chữ → hai byte, quyết định bị từ chối,
STOP và bộ đếm heartbeat. Không thêm nút/phím vào luồng viết.

- Chỉ `unknown_v2` được tạo lệnh. Model cũ dùng để đối chiếu.
- Mỗi sample ID được xử lý một lần; xem kết quả, polling, gán nhãn thật và gửi
  lại request không phát lại chữ đó. Một lần viết mới cùng chữ vẫn là lệnh mới
  (cần cho việc tăng/giảm tốc nhiều lần).
- Kết quả cũ trong `data/live_eval` không được phát lại khi mở trang.
- `spi_enabled=false` nghĩa là **đầu ra vật lý bị tắt**; xem `spi.mode=dry_run`
  và `spi.physical_output=false` để biết trạng thái mô phỏng.
- Camera web hiện là một người thử, không phải xác thực từ thành viên khác.
  Không nhận trạng thái xác thực do JSON của trình duyệt tự khai báo.

Demo riêng, không cần camera/model, dùng kết quả giả lập có đánh dấu rõ:

```powershell
python -m airwrite.spi_demo --output reports/spi/demo.json
```

Nếu dùng Python đã chuẩn bị trong workspace, thay `python` bằng
`../../work/toolchain/python/python.exe`. Demo kiểm tra bốn chữ, UNKNOWN,
chặn lặp, chữ mới cùng nhãn, mất quyền, hết hạn frame và STOP khi đóng.
Đây là kiểm tra giao thức; không đo độ chính xác model hoặc SPI trên chân.

## Giao thức để bàn giao cho bộ nhận Bluepill

Mọi giá trị nằm trong `config/reference.json`. **Chưa phải bảng mã chính thức.**
`E034/FA59/14DB/2A33` lấy từ ví dụ trong đề; ánh xạ vào S/G/R/T cũng là tham chiếu.
STOP/heartbeat phải được nhóm thống nhất và được phép dùng trước khi bật thật.

| Ý nghĩa | Mã tham chiếu | Hai byte trên MOSI, theo thứ tự |
|---|---|---|
| S — quay thuận | E034 | `0xE0, 0x34` |
| G — quay ngược | FA59 | `0xFA, 0x59` |
| R — tăng tốc | 14DB | `0x14, 0xDB` |
| T — giảm tốc | 2A33 | `0x2A, 0x33` |
| STOP | 0000 | `0x00, 0x00` |
| Heartbeat | A55A | `0xA5, 0x5A` |
| UNKNOWN / điểm dưới ngưỡng | Không có | Không có lệnh chữ |

- Jetson làm SPI Master. Bluepill dự kiến làm Slave.
- Mode 0 (CPOL=0, CPHA=0), 8 bit mỗi word, MSB trước trong mỗi byte;
  **byte cao trước byte thấp**: `word = (rx[0] << 8) | rx[1]`.
- Một transaction là đúng **2 byte** trong một khoảng CS/NSS mức thấp.
  Không gửi chuỗi ASCII `"E034"`, không thêm newline, dấu cách hoặc ký tự `0x`.
  Ví dụ mã `0224` phải giữ nguyên byte đầu `0x02`.
- Master dùng một lời gọi `xfer2([high, low])`, CS phần cứng active-low.
  Tần số cấu hình tham chiếu 100 kHz, khoảng nghỉ tối thiểu 2 ms giữa transaction.
  Những giá trị này cần đo/kiểm chứng với phần cứng đã chọn.
- Slave phải bỏ transaction thiếu/thừa byte, đồng bộ lại theo cạnh NSS và
  chỉ nhận sáu mã nằm trong bảng; không ghép byte thiếu với transaction sau.
  Chỉ `HAL_SPI_Receive_IT(..., 2)` mà không xử lý NSS/lỗi nhận chưa chứng minh
  được khả năng phục hồi gói thiếu byte.
- Giao thức 2 byte hiện không có sequence number, CRC hoặc ACK. Master trả
  về thành công không chứng minh Bluepill đã nhận/thực thi. Không tự retry
  lệnh tăng/giảm tốc vì có thể thực thi hai lần.

Tài liệu thư viện mô tả `xfer2` giữ chip-select giữa các block:
[Python spidev](https://pypi.org/project/spidev/). Vẫn phải đo SCK/MOSI/NSS
bằng logic analyzer khi có Jetson thật.

## STOP, heartbeat và quyền điều khiển

Worker riêng kiểm tra mỗi 20 ms, không chạy inference hoặc đọc camera. Khi
context còn hợp lệ, gửi heartbeat mỗi 100 ms theo đồng hồ monotonic. Lease
được giới hạn bởi cả tuổi frame (250 ms) và thời hạn xác thực (tối đa 500 ms).
Polling web không gia hạn lease; một kết quả inference chậm cũng không được
dùng để gia hạn frame cũ.

| Tình huống | Hành vi master |
|---|---|
| Khởi động/đóng bình thường | Gửi STOP |
| Chữ được model chính chấp nhận, context còn đúng | Một lần gửi mã chữ |
| UNKNOWN, dưới ngưỡng, nét không đạt | Không gửi mã chữ; STOP nếu có lệnh trước đang hoạt động |
| Đổi target, mất quyền, mất tay/không xác minh chủ tay | STOP, ngừng heartbeat cho context đó |
| Camera đứng/tab ngừng gửi frame | Lease hết hạn → STOP, ngừng heartbeat |
| V hủy nét/chữ đang xem | STOP, hủy context hiện tại |
| Tắt camera/đổi profile | STOP |
| Lỗi truyền hoặc nhật ký | Khóa bộ phát, thử STOP; không tự phát lại |
| Tiến trình bị kill, treo syscall SPI hoặc mất dây | Có thể không gửi được STOP; cần watchdog độc lập phía STM32 |

**Hợp đồng phía STM32 cho thành viên nhận phần động cơ:** khởi động ở trạng
thái dừng; STOP phải có hiệu lực ngay; heartbeat chỉ làm mới hạn sống, không
tự khởi động lại động cơ sau STOP. Dừng nếu không nhận transaction hợp lệ
trong 500 ms theo cấu hình đã thống nhất; mã lạ/gói lỗi không gia hạn hạn sống.
Mất tín hiệu SPI không được giữ PWM vô thời hạn. Đây là yêu cầu cần triển khai
ở receiver, chưa được bản master này bảo đảm thay cho firmware.

## Chặn lặp và nhật ký

`runs/spi/dry_run.sqlite3` chứa hai bảng:

- `decisions`: sample ID duy nhất, kết quả, model, mã, target và lý do từ chối.
- `transmissions`: từng lần gọi transport, hai byte, loại, thời gian, lỗi.

Quyết định được commit trước khi gọi bus. Nếu tiến trình chết giữa commit và
truyền, lệnh có thể chưa tới receiver nhưng sẽ không tự được thử lại. Đây là
**tối đa một lần thử gửi cho mỗi sample ID**, không phải cam kết thực thi đúng
một lần. Giữ file nhật ký khi khởi động lại để giữ chặn lặp. Không dùng lại
sample ID; viết lại tạo UUID mới. Nhật ký phần cứng và mô phỏng dùng file riêng.
Lịch sử trong RAM có giới hạn; chặn lặp nằm trong SQLite và không xóa theo mốc
4.096 mẫu. Nhật ký lưu lâu dài sẽ tăng dung lượng và cần lưu trữ theo buổi khi
triển khai dài ngày; không xóa tự động trong lúc vận hành.

Lỗi transport được khóa tới khi khởi động lại sau khi sửa lỗi. Lần gửi có lỗi
có thể đã đến receiver: không tự retry và không đổi sample ID chỉ để phát lại.

## Adapter module xác thực của nhóm

API Python là API tin cậy trong tiến trình, không phải endpoint để người dùng
gửi nhãn tùy ý. `TargetContext` từ provider phải thuộc đúng frame và có cổ tay
phải thuộc người mục tiêu. Luồng native `airwrite.run` đã dùng cùng `SpiEngine`:
provider → chọn tay đúng người → recorder → classifier → bộ phát.

```python
# Timestamps dùng time.monotonic() trong tiến trình hiện tại.
ticket = spi.observe(target.track_id, captured_at, target.valid_until,
    authorized=usable_auth, owner_verified=selected_right_hand is not None,
    source='team_provider')

# Chụp ticket trước inference; không lấy ticket mới để hợp thức hóa kết quả cũ.
# prediction là kết quả nội bộ từ DrawingRecognizer, không từ trình duyệt.
decision = spi.submit_prediction(prediction, drawing.target_id, ticket)
```

Đổi target, hết lease rồi được cấp lại cho cùng người, hoặc STOP đều làm ticket
cũ mất hiệu lực. Chữ bị từ chối hoặc không có quyền cũng được đánh dấu đã xử lý,
không đợi đến khi có quyền rồi tự phát lại.

Native `airwrite.run` giữ adapter camera/recorder trước phiên bản web để tương
thích và đã cập nhật đường phát SPI; không phải bản sao toàn bộ điều khiển tay
v0.8.1 của web. Engine SPI có thể gọi trực tiếp từ runtime của nhóm. Việc hợp
nhất provider nhóm vào luồng camera web hiện tại vẫn là bước tích hợp tiếp theo.

## Khi có Jetson thật

Web chỉ cho phép dry-run, không mở chân SPI. Bộ phát thật hiện bị khóa bởi:

1. `mapping_confirmed`, `control_codes_confirmed` và `spi.hardware_confirmed`
   phải được xác nhận sau khi chốt bảng mã, đo/kiểm tra bus và cấu hình đúng máy.
2. Native runtime phải dùng provider thật; DemoProvider bị chặn.
3. Calibration model phải được xác nhận triển khai; hiện vẫn giữ
   `deployment_confirmed=false` vì chưa nghiệm thu camera/provider thật.

Không đổi các cờ để bỏ qua việc tích hợp. `bus=0, device=0` không phải khẳng
định về chân/bus của mọi Jetson. Model Jetson/JetPack chưa chốt nên chưa đưa
sơ đồ chân cố định hoặc thay pinmux trên máy nào.

[NVIDIA — cấu hình expansion header](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/HR/ConfiguringTheJetsonExpansionHeaders.html)
mô tả Jetson-IO/pinmux cho dòng Orin ở Jetson Linux 36.4.4. Cần tài liệu đúng
board và JetPack của nhóm trước khi bật SPI; tài liệu này không thay cho sơ đồ
phần cứng của board khác. Cài `.[spi]` trên Linux phù hợp với môi trường Jetson
đã chọn; các thư viện ML/MediaPipe cũng cần kiểm tra tương thích riêng.

Sau khi chốt: kiểm tra bus bằng logic analyzer khi chưa nối động cơ; nhận
đúng hai byte trên Bluepill qua UART/debugger; rồi mới giao callback đã giải
mã cho thành viên làm PWM/driver. Phần Bluepill nhận và giải mã là bước VXL
tiếp theo của bạn. PWM, driver và vận hành động cơ do thành viên khác làm.

## Mã nguồn và kiểm thử

- `airwrite/spi_engine.py`: worker, lease/ticket, quyết định, chặn lặp bền vững.
- `airwrite/protocol.py`: validate cấu hình, đóng gói uint16, transport.
- `airwrite/recognition_web.py`: nối kết quả thật sang dry-run.
- `airwrite/run.py`: adapter native với provider thật/demo.
- `airwrite/spi_demo.py`: demo giao thức độc lập camera/model.
- `tests/test_spi_engine.py`, `tests/test_recognition_spi.py`: kiểm tra byte,
  lỗi, stale/đổi target, background heartbeat, persistence và tích hợp web.

Các test dùng transport giả, không phải phép đo tín hiệu vật lý hoặc nghiệm
thu firmware. Bộ dữ liệu và checkpoint đã chốt không được thay đổi ở bước SPI.

Đợt kiểm tra v0.9.0: **187/187 test Python**, kiểm tra cú pháp JavaScript và
compile Python đều qua. `tools/verify_spi_engine.py` chạy hai checkpoint thật
trên bốn quỹ đạo cũ: đúng bốn mã, chặn gửi lại, từ chối một nét thẳng; hash 800
file PNG/JSON camera trước/sau giống nhau. Đây là regression bằng mẫu cũ, không
phải độ chính xác camera mới. Hai checkpoint vẫn giữ hash gốc.

Báo cáo: `reports/spi/verification.json`, `reports/spi/model_integration.json`,
`reports/spi/demo.json`, `reports/spi/pytest.xml`. HTTP localhost trả 200; bảng
SPI đã được quan sát trong trình duyệt và không có lỗi console. Chưa kiểm tra
SCK/MOSI/NSS trên Jetson hoặc khả năng nhận thực tế của Bluepill.
