# Model assets

`hand_landmarker.task` là model pretrained của MediaPipe, tải từ Google:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

SHA-256: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.

Model duy nhất trong bản GitHub là `experiments/personalized_v5/classifier.pt`
(UNKNOWN v5), SHA-256 `c331363a3273d9227d5f336bc60a9976f5afd9a62550310c35451dcbb4e23fe1`.
`experiments/personalized_v5/calibration.json` chứa ngưỡng 0,95, margin 0,90 và
SHA-256 của checkpoint. Không đưa model 100 mẫu hoặc baseline cũ lên GitHub.
`inference_config.json` ghi hợp đồng ảnh vào và thứ tự năm lớp.

Kết quả/giới hạn được ghi trong `../docs/engine-2.md` và `../reports/training/`.
Đây là model prototype có đánh giá trong cùng buổi, không phải chứng nhận cho
người/buổi mới hoặc mọi chữ lạ. Hand Landmarker chỉ cung cấp keypoint; classifier
riêng mới nhận diện ảnh chữ.

Checkpoint v5 chứa CNN, lớp cá nhân hóa, mạng S/G/OTHER và từ chối hỗ trợ; gọi qua
`airwrite.model.Classifier`. Chi tiết và đánh đổi: [UNKNOWN v5](../docs/personalized-v5.md).

Các tệp cần thiết và SHA-256 nằm trong
`assets_manifest.json`; chạy `python tools/verify_model_assets.py` sau khi
tải Hand Landmarker để kiểm tra đủ bộ. Dữ liệu huấn luyện không nằm trong Git.

Hash JSON trong manifest chuẩn hóa CRLF thành LF; các tệp nhị phân được kiểm
tra nguyên byte. Những model lịch sử còn trên máy gốc đều bị Git bỏ qua.
