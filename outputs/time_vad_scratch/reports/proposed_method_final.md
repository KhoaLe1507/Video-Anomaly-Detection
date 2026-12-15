# Proposed method hoàn chỉnh (2026-12-15) — chốt để chạy, chưa train
Thay thang từng bước trong `proposed_method.md` mục 5. Các số đo làm nền vẫn ở file đó.

**Ý chính (sửa 2026-12-15 sau góp ý của người dùng): khắc phục F1, lỗi ranh giới thời gian.** Mô hình so cảnh hiện tại với quá khứ gần của chính video, có pha "sau tai nạn" riêng, và được train trực tiếp trên các cặp khung quanh ranh giới.

**Chống đếm khung là điều kiện kiểm soát, không phải ý chính.** Nó bảo đảm mức tăng đến từ việc nhìn cảnh. Nó không tự làm tăng AUC thường và có thể làm giảm: cộng thêm số thứ tự khung đưa encoder từ 0,8506 lên 0,8785 trên test, và phương pháp từ chối phần lợi này.

**Chỉ số của F1:** `tools/f1_metrics.py`, AUC của khung tai nạn so với từng nhóm khung bình thường (trước 0–2 s, sau 0–2 s, xa).

## Kiến trúc lúc chạy (online, không detector, không trọng số có sẵn)
1. R(2+1)D-18 nhân quả `rf9`, ảnh 224×224, lưới 14×14 mỗi khung.
2. Mốc quá khứ theo từng ô: trung bình trượt 1 s và 4 s; đầu vào `z, z−m_1s, z−m_4s`.
3. Điểm từng ô, gộp 10% ô cao nhất với trung bình toàn khung.
4. GRU 128 chiều, ba pha trước / trong / sau; điểm khung = P(trong).

## Cách train
| Loss hoặc kỹ thuật | Vai trò |
|---|---|
| CE ba pha, trọng số cân bằng theo vị trí trong đoạn | chống đếm khung |
| Đoạn bắt đầu ngẫu nhiên, reset trí nhớ ngẫu nhiên | chống đếm khung |
| Xếp hạng cặp cùng số thứ tự khung, khác video | chống đếm khung |
| Xếp hạng cặp trong 2 s quanh ranh giới, cùng video | F1 |
| BCE theo ô từ bbox DoTA (chỉ khi train) | F2, non-ego |
| Chưng cất từ bản hai chiều | F0 |

## Bảng chính: 9 lần train (`scripts/stream_runs.sh <tên>`)
`teacher, full, wo_anticlock, wo_memory, wo_region, wo_phase, wo_distill, res112, encoder`.
`wo_phase` và `res112` so với `wo_distill`, vì không dùng được cùng thầy. Sau đó: `full` + dữ liệu thêm (C4), và 3 seed cho `full`, `wo_anticlock`, `encoder`.
Đo trên val: AUC, AUC cùng vị trí, ego / non-ego, bootstrap ghép cặp. Test chấm một lần khi đã chốt.

**Điều bác bỏ ý chính:** `full` không hơn `encoder` ở nhóm khung 0–2 s trước và sau tai nạn. **Điều bác bỏ phần chống đếm khung:** `full` không hơn `wo_anticlock` về AUC cùng vị trí. Cần 3 seed: hai mô hình cùng code train trên hai nửa dữ liệu đã chênh 0,7 điểm trên test.

## Tính mới: đã tra gì
- Chưa tìm thấy bài nào xử lý việc mô hình online đếm khung trên DoTA. Tìm kiếm không đủ để khẳng định là bài đầu tiên.
- Thiên lệch vị trí **đã biết** ở bộ dữ liệu khác: DAD có tai nạn ở 10 khung cuối (theo kết quả tìm kiếm về STAGNet 2508.15216 và DSTA 2106.10197, chưa đọc toàn văn); moment retrieval (2009.00325). Phải trích dẫn.
- "Strictly Causal Streaming VAD" (2608.24810): SSM tự giám sát trên Ped2 / Avenue; phần đã đọc không có DoTA, chưng cất hay xử lý vị trí. Không trùng.
- Chưa đọc: bài PromptTAD, ISCRTAD, MASC.

## Chưa biết
Batch 8 và learning rate 2e-4 là tạm, chờ đo bộ nhớ GPU. Chưa có số AUC nào. Các trọng số loss chưa được chỉnh.
