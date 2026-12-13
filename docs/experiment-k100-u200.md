# Thử Kaggle 100 ảnh/chữ và UNKNOWN 200

Đây là thí nghiệm bổ sung theo đề xuất của người dùng. Không xóa dữ liệu hoặc
ghi đè model đã bàn giao. Kết quả dưới đây là **validation**, không phải một
phép đo test mới.

## Câu hỏi và cách kiểm tra

Về số file, 100 air + 100 Kaggle cho mỗi chữ tạo 200 mẫu/lớp S/G/R/T, ngang
với 200 UNKNOWN. Đó là giả thuyết hợp lý. Tuy nhiên số file không đồng nghĩa
trọng số học khi đã dùng source/class-balanced sampling.

Để so sánh công bằng với bản cũ, quota 100/200 được lấy **từ pool train cũ**;
giữ nguyên toàn bộ validation, không rút ảnh validation/test đưa vào train.
Air trong train giữ nguyên 60/chữ, còn 20/chữ validation và 20/chữ test đã tách.

| Pool train | Đối chứng đầy đủ | Tập con đề xuất |
|---|---:|---:|
| Air S/G/R/T | 60/chữ | 60/chữ |
| Kaggle S/G/R/T | 800/chữ | 100/chữ |
| Kaggle UNKNOWN | 800 | 200 |
| Tổng ảnh train độc lập | 4.240 | 840 |

UNKNOWN tập con có 9–10 ảnh cho từng chữ trong 22 chữ còn lại. Mọi ảnh đều
lấy từ dataset đã chốt; không thêm nguồn hoặc ảnh giả mới.

## Những yếu tố được giữ giống nhau

- Cùng feature extractor ImageNet đóng băng; đó cũng là phase của checkpoint
  tốt nhất hiện tại. Đây không phải so sánh mọi cách fine-tune toàn mạng.
- Cùng initialization trong mỗi cặp, optimizer, augmentation đã cache và validation.
- Cùng 4.240 lượt rút mẫu/epoch để không nhầm ít dữ liệu với ít bước tối ưu hơn.
- Cùng tối đa 16 epoch, early stopping 3 epoch, chính sách chọn checkpoint 70%
  F1 camera + 30% F1 public.
- Cùng trọng số năm lớp ngang nhau; nguồn air/public trong mỗi chữ vẫn 70/30.
- Ba seed tối ưu 42, 7, 2026 trên một tập con chọn bằng seed=42.

Do sampling giữ nguyên, cả hai vẫn có kỳ vọng 56% lượt air / 44% lượt public.
Thay đổi chính là độ đa dạng của các ảnh có thể được rút, không phải tăng
trọng số camera so với bản đã cân bằng.

## Kết quả trung bình ba seed

| Validation metric | Đối chứng đầy đủ | Kaggle 100/chữ + UNKNOWN 200 |
|---|---:|---:|
| Accuracy air | 100% | 100% |
| Macro-F1 public | 0,9505 | 0,9220 |
| Chữ public hợp lệ được chấp nhận đúng sau ngưỡng | 83,92% | 65,33% |
| UNKNOWN public bị chấp nhận sau ngưỡng | 2% | 2% |

Ngưỡng từng model được chọn trên validation dưới cùng ràng buộc UNKNOWN
false-accept ≤2% và wrong-command ≤1% theo nguồn. Vì vậy hàng 2% là điều kiện
đã dùng để chọn ngưỡng, không phải bằng chứng đạt 2% với dữ liệu chưa thấy.

Bản nhỏ vẫn nhận tốt các mẫu air hiện có nhưng cần từ chối nhiều chữ public
hợp lệ hơn để giữ mức nhận nhầm UNKNOWN đó. Trên tập con này chưa có bằng
chứng giảm Kaggle giúp cải thiện. Model chính được giữ nguyên.

## File và giới hạn

- `data/experiments/k100_u200/`: manifest train/validation và báo cáo chọn mẫu.
- `reports/experiments/k100_u200/`: toàn bộ số liệu từng seed và comparison.json.
- `models/experiments/k100_u200/`: model ứng viên và ngưỡng riêng, chưa được thay vào model chính.

SHA-256 model chính trước/sau vẫn là
`93ea47b8ec334dce178442d892a05da4e3e91a1e4ccc8c67d00bdca20720d94e`.

Giới hạn: chỉ một seed chọn tập con; ba seed là seed huấn luyện. Metadata air
vẫn một người/buổi và không có UNKNOWN air. Validation đã dùng cho chọn model
và ngưỡng; không coi đây là kết quả triển khai hoặc kết luận mọi tập 100/200
đều kém hơn. Không sử dụng lại tập test trong thí nghiệm này.
