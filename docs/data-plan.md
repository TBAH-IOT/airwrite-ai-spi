# Kế hoạch dữ liệu đã chốt

## Dataset hiện có

Public đã tải/chuẩn hóa: S=1.000, G=1.000, R=1.000, T=1.000, UNKNOWN=1.000.
Nguồn A–Z CSV của Sachin Patel trên Kaggle, version 5. UNKNOWN lấy từ 22 chữ
khác, mỗi chữ 45 hoặc 46 mẫu, không dùng augmentation để giả số mẫu độc lập.
Hash/cấu hình nguồn được lưu trong `data/public/kaggle_az/dataset_report.json`.

Đã kiểm tra 5.000 ảnh với manifest/sidecar và hash, ảnh grayscale 224×224, chữ
được phóng đúng vùng; không có raster trùng trong subset. Nhãn đến từ dataset
gốc; kiểm tra tự động không chứng minh mọi nhãn gốc đều đúng hoặc mọi kiểu chữ
đều phù hợp ứng dụng. Contact sheet giúp kiểm tra trực quan ban đầu.

## Dữ liệu tự thu dự kiến

Bạn đã hỏi việc thêm 100 ảnh tự viết mỗi lớp. Mốc khởi đầu có thể là:

| Người | S | G | R | T | UNKNOWN |
|---|---:|---:|---:|---:|---:|
| Thành viên 1 | 25 | 25 | 25 | 25 | 25 |
| Thành viên 2 | 25 | 25 | 25 | 25 | 25 |
| Thành viên 3 | 25 | 25 | 25 | 25 | 25 |
| Thành viên 4 | 25 | 25 | 25 | 25 | 25 |
| Tổng dự kiến | 100 | 100 | 100 | 100 | 100 |

Đây là kế hoạch, **chưa có 500 mẫu camera thật trong bản giao**. PNG phải được
tạo từ quỹ đạo đầu trỏ của chính collector; viết trên giấy rồi chụp lại vẫn có
khác biệt với ảnh chữ mà inference sẽ nhận.

UNKNOWN thật nên gồm nhiều chữ ngoài bốn chữ, nét nguệch ngoạc và chữ thiếu nét
nhưng còn qua quality gate. Một mẫu UNKNOWN là một nhãn chung; không cần viết
100 mẫu cho từng chữ lạ. Blank/quá ít điểm được quality gate loại sớm.

## Chia tập và cân bằng nguồn

Split theo người nếu muốn kiểm tra người mới. Nếu chỉ có một/vài người, split
theo buổi và ghi rõ chỉ đánh giá khả năng chuyển sang buổi mới. Chia trước
augmentation, giữ cùng lần viết và các biến thể trong cùng tập.

Với bốn người và mỗi người 25 mẫu/lớp, tool sẽ dành hai người cho train, một cho
validation và một cho test: khoảng 50/25/25 mẫu camera mỗi lớp. Dữ liệu public
chỉ thêm vào train. Đây là cách chia theo nhóm, không cố ép tỉ lệ 70/15/15 khi
chỉ có bốn người.

Train baseline dùng sampling cân bằng theo cặp class/source. Vì vậy 1.000 ảnh
public không tự động có trọng số gấp 20 lần 50 mẫu air của train trong ví dụ.
Cần đo trên validation để điều chỉnh sampling/augmentation; không bảo đảm việc
cân bằng luôn là điểm tối ưu.

Thêm dữ liệu thật phù hợp có thể cải thiện khả năng thích nghi. Kết luận dựa
trên test độc lập: macro-F1, confusion matrix, tỉ lệ chữ đúng được chấp nhận,
tỉ lệ chữ sai/UNKNOWN tạo lệnh và latency. Không hứa trước một mức accuracy.
