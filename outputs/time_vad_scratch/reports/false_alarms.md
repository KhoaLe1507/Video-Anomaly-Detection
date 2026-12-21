# Báo nhầm khi đường bình thường (2026-12-16)
Khung bình thường cách tai nạn > 1 s (trước) hoặc > 1,5 s (sau), 1.376 video test, mỗi 5 khung (10.495 khung). Ngưỡng mỗi model: max TPR−FPR. Không làm mượt.

Tỷ lệ báo nhầm, 20% khung có giá trị thấp nhất → 20% cao nhất (AUC dự đoán báo nhầm):
| Đặc điểm | Baseline R(2+1)D | MOVAD |
|---|---|---|
| Hình thay đổi trong 0,5 s | 5% → 22% (0,643) | 4% → 23% (0,642) |
| Chuyển động ngang của cả khung | 8% → 22% (0,617) | 9% → 24% (0,620) |
| Chuyển động cục bộ | 4% → 17% (0,603) | 4% → 17% (0,599) |
| Ban đêm (0/1) | 14% → 12% (0,488) | 15% → 15% (0,503) |
| Độ sáng | 11% → 15% (0,518) | 15% → 16% (0,507) |

Cả 8 phép đo hình ảnh cộng lại: AUC 0,66. Một nửa số khung báo nhầm nằm ở 10% số video.

Xem bằng mắt 32 đỉnh chọn ngẫu nhiên trong 241 đỉnh mà cả hai model cùng báo (3 khung mỗi đỉnh, một người xem, không mù): trước tai nạn (16) phần lớn là xe khác ở gần, cắt ngang hoặc rẽ ở giao lộ; sau tai nạn (16) khoảng 6–7 đỉnh còn thấy hậu quả (khói, xe hỏng trên đường, xe mình ngoài lề đường). `ZIts2XH28SA_003657` nhãn kết thúc ở khung 36 nhưng khung 56–66 cảnh vẫn đang lộn nhào.

Chưa đo được: khoảng cách tới xe khác (chưa có detector), nên "xe ở gần" là nhận xét bằng mắt, chưa phải số đo.
Chạy lại: `tools/false_peak_features.py`, `tools/false_peak_compare.py`, `tools/shape_taxonomy.py`.
