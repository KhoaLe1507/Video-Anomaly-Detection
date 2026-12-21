# Lỗi F1, F2 trên MOVAD (2026-12-16)
Điểm từng khung lấy từ bản phát hành v1.0 của tác giả MOVAD (`results-690.pkl`, cấu hình v4_2). Tính lại đúng AUC 82,17 (và 80,09 cho v4_1). File không có tên video: 1.376 video được khớp theo thứ tự và dấu hiệu, nhãn khớp từng khung ở cả 1.376 video.
Cùng 1.376 video, khung t ≥ 4, bất thường = start ≤ t < end, không làm mượt. Khoảng trong ngoặc: bootstrap 95% theo video.

| AUC khung bất thường so với | MOVAD | Baseline R(2+1)D, 1 góc nhìn |
|---|---|---|
| Mọi khung bình thường | 82,2 | 82,8 |
| Trước > 2 s | 85,1 | 86,6 |
| Trước 0–2 s | 82,3 | 80,6 |
| **Sau 0–2 s** | **76,2** | **78,8** |
| Sau > 2 s | 86,1 | 86,7 |
| Ego / non-ego | 85,7 / 77,2 | 86,9 / 77,1 |

MOVAD − baseline: trước 0–2 s +1,7 [+0,8; +2,6]; sau 0–2 s −2,6 [−3,5; −1,8].

| Sau khi kết thúc | MOVAD | Baseline |
|---|---|---|
| 0–0,5 s | 62,9 | 68,3 |
| 0,5–1 s | 75,8 | 78,7 |
| 1–1,5 s | 82,7 | 83,8 |
| 1,5–2 s | 85,9 | 86,3 |

## Kết luận
1. MOVAD cũng mắc F1 và F2. Trí nhớ LSTM không đi kèm lỗi nhỏ hơn ở lúc kết thúc.
2. Lỗi lúc kết thúc tập trung trong 1 s đầu; sau khoảng 1,5 s thì hết. Vậy giả thuyết "xe méo nằm yên trông giống đang tai nạn" **không được ủng hộ**; hợp hơn với "tắt báo động chậm" hoặc mốc kết thúc mơ hồ.
3. Mốc so 1 s và 4 s của khối [B] không hợp với lỗi này: trong 1 s đầu sau khi kết thúc, khung 1 s trước vẫn nằm trong tai nạn. Cần thêm mốc ngắn (khoảng 0,3–0,5 s). Chưa thử.
4. Chưa biết phần nào của lỗi là do nhãn mơ hồ. Khác biệt kiến trúc, pretrain và độ phân giải giữa hai model không được tách riêng.

Chạy lại: `tools/movad_release_scores.py`, `tools/f1_compare.py`, `tools/boundary_bins.py`.
