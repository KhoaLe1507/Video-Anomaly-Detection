# Proposed method v3: Ghi – Giữ – Nhả (2026-12-17) — bản thiết kế, chưa code, chưa train
Thay ý "so với quá khứ" trong `proposed_method_final.md` (đã rút lại) và ý "hai nhánh nhanh/nhớ" chung chung.

## Vì sao không chỉ là "nhánh nhanh + nhánh nhớ"
MOVAD đã có trí nhớ ngắn (Video Swin) + dài (LSTM). Code MOVAD gộp khung về 6×6 ô rồi làm phẳng thành MỘT vector trước LSTM: không có trạng thái riêng cho vùng/vật.

## Trần của từng hướng sửa (oracle, dùng nhãn, KHÔNG phải kết quả phương pháp) — `tools/repair_ceiling.py`
1.376 video test, t ≥ 4, online, không làm mượt.
| Sửa hoàn hảo một lỗi | Baseline 82,8 | MOVAD 82,2 |
|---|---|---|
| 1 s đầu tốt bằng 1 s kế tiếp | 86,2 | 86,2 |
| Giữ điểm đến đúng lúc hết | 90,2 | 88,0 |
| Giữ nhưng nhả chậm 1 s | 84,5 | 83,3 |
| Bắt đầu + giữ | 93,9 | 92,2 |
| Bắt đầu + giữ, nhả chậm 1 s | 88,0 | 87,3 |
| Non-ego được chấm như ego | 86,9 | 85,6 |
Giữ điểm có trần cao nhất nhưng chỉ khi nhả đúng lúc. Trần lạc quan: chỉ giữ trên khung tai nạn thật, không giữ báo nhầm.

Nhãn DoTA val: vật đầu tiên có bbox vẫn còn ở 30% cuối tai nạn trong 96% video non-ego, 77% video ego có bbox; 11,6% video ego không có bbox nào. Bbox chỉ có trong đoạn tai nạn nên không cho biết vật ra sao sau khi hết.

## Kiến trúc (online, 224 px, 1 góc nhìn, không detector, không pretrained)
1. **A. Encoder** R(2+1)D-18 nhân quả `rf9` → 14×14 ô × 128 chiều, thêm 1 ô "toàn khung" (cho ego không có vật).
2. **B. Ghi (bắt đầu).** Điểm từng ô, gộp 10% ô cao nhất → xác suất bắt đầu `on_t`, bằng chứng trực tiếp `e_t`, và đặc trưng vùng nghi ngờ `w_t`.
3. **C. Giữ (trí nhớ vật gặp nạn).** Vector `m` 128 chiều + bản đồ vị trí cũ. Mỗi khung: `m` làm query, cross-attention trên 197 ô, có ưu tiên gần vị trí cũ → đặc trưng vật hiện tại `r_t`, độ khớp `c_t`. `m` cập nhật bằng GRUCell; `on_t` quyết định mức ghi vật mới.
4. **D. Nhả (kết thúc).** `off_t = MLP(r_t, m, c_t, độ dịch của vật so với nền)`.
5. **Điểm:** `P_t = P_{t-1}(1 − off_t) + (1 − P_{t-1}) on_t`, `P_0 = e_0`. Điểm tai nạn = `P_t`. Không có bước làm mượt sau mô hình; đây là một phần của mạng, train end-to-end.

## Loss
BCE khung trên `P_t` (cân bằng theo vị trí) + BCE trên `on_t`/`off_t` ở các khung chuyển + BCE theo ô từ bbox + CE của attention C theo `obj_track_id` (khớp đúng vật) + xếp hạng cặp cùng vị trí khung. Bbox chỉ dùng khi train. Chưng cất từ bản offline: để ngoài bản chính.

## Rủi ro và phép kiểm tra
- **Đếm khung.** Bộ lọc với `on`, `off` không đổi, không nhìn ảnh, bắt đầu từ 0 đạt AUC 55,7; bắt đầu ở điểm cân bằng: 50,0 (`tools/clock_filter_check.py`). Bắt buộc báo AUC cùng vị trí; đoạn train bắt đầu ngẫu nhiên, reset ngẫu nhiên.
- **Giữ luôn báo nhầm.** Đo độ dài báo nhầm; nếu tăng thì `off_t` không hoạt động.
- **Nhãn kết thúc có cả "vật đứng yên"**, nên nhả khó và có phần chủ quan.

## Ablation
| Chạy | Trả lời |
|---|---|
| encoder + vùng | mốc |
| + GRU toàn khung (kiểu MOVAD) | trí nhớ thường được bao nhiêu |
| + công thức P_t, `off` từ vector toàn khung (kiểu RED) | riêng công thức |
| + trí nhớ vật (đầy đủ) | **đóng góp chính** |
| bỏ giám sát `obj_track_id` | có cần bbox không |
Bác bỏ ý chính nếu bản đầy đủ không hơn bản "off từ toàn khung" về AUC cùng vị trí và ở khung > 2,5 s.

## Tính mới (theo các tìm kiếm đã làm; chưa đủ để nói "đầu tiên")
- **Không mới:** công thức `P_t` giống hệt lớp RED trong phát hiện âm thanh (2601.04178, GRU hai chiều, không real-time); MATR (2408.02957) có decoder riêng cho start và end, nhớ theo cả đoạn; StartNet (1903.09868) tách điểm hành động và điểm bắt đầu; TRecViT (2412.14294) có trạng thái hồi quy theo từng ô; cross-attention với trí nhớ phổ biến ở nhiều bài.
- **Chưa thấy:** trí nhớ của chính vật gặp nạn điều khiển lúc nhả điểm, cho phát hiện tai nạn dashcam online.
- DSTMIN (2026, Sensors) báo 80,9 trên DoTA, RGB. MASC, bài dual-stream 2025, MiniROAD: trang chặn truy cập, chưa đọc toàn văn. ISCRTAD: không tìm thấy.

## Kỳ vọng
Khoảng 86 (85–87), phán đoán. Cần lấy lại khoảng 1/3 phần tăng của trần "bắt đầu + giữ" (82,8 → 93,9).

## Phép thử trên CPU: tiêu chí chốt trước khi có kết quả (2026-12-17)
Encoder `fold0` đứng yên (112 px, 8 khung). Phần đầu train trên video nửa 1 (encoder chưa thấy), chấm trên 328 video val, mỗi 2 khung. Bốn bản cùng phần chấm ô, chỉ khác phần thời gian: `frame`, `gru`, `red`, `whr`; 3 seed. Cài đặt chọn trên 15% nguồn train (`--dev`), không chọn trên val.
- **Đạt:** `whr` hơn `gru` về AUC cùng vị trí, CI 95% không chứa 0; và hơn `red` (nếu không, trí nhớ vật không có tác dụng riêng).
- **Một phần:** dương nhưng CI chứa 0 → chưa kết luận.
- **Không đạt:** ≤ 0 → sửa thiết kế trước khi dùng GPU.
Không đo được: ảnh 224, train cả encoder. Encoder học nửa dữ liệu nên AUC tuyệt đối không so với 82,9.
