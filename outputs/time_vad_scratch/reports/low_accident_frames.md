# Vì sao khoảng 1/3 khung tai nạn bị chấm quá thấp? (2026-12-16)
16.103 khung tai nạn (mỗi 3 khung), 1.376 video test. "Quá thấp" = dưới ngưỡng max TPR−FPR của từng model. Không làm mượt.

Tỷ lệ bị chấm thấp, nhóm 20% nhỏ nhất → 20% lớn nhất:
| Đặc điểm | Baseline | MOVAD |
|---|---|---|
| Chuyển động của vật gặp nạn so với nền | 62% → 16% | 55% → 18% |
| Hình thay đổi trong 0,5 s | 54% → 10% | 45% → 13% |
| Kích thước vật | 56% → 20% | 50% → 17% |
| Chỉ non-ego: chuyển động của vật | 64% → 28% | 58% → 28% |
| Chỉ non-ego: kích thước | 60% → 40% (thấp nhất 32%) | 54% → 37% (thấp nhất 32%) |

Theo thời gian từ lúc bắt đầu: 0–0,3 s 48% / 57%; 1–1,5 s 19% / 18%; 2,5–4 s 35% / 28%; > 4 s 46% / 38% (baseline / MOVAD).

Mô hình chung (GEE, cụm theo video), odds ratio bị chấm thấp, baseline | MOVAD: 0,5 s đầu 3,10 | 5,12; chuyển động của vật (+1 độ lệch chuẩn) 0,51 | 0,54; kích thước 0,77 | 0,73; lệch tâm 1,34 | 1,62; non-ego 1,23 | 1,41; ban đêm 1,42 | 1,14 (MOVAD: khoảng tin cậy chứa 1).

Đây là tương quan, không phải nhân quả: ít chuyển động cũng có thể đơn giản là ít bằng chứng hơn. Baseline và MOVAD khác nhau nhiều thứ, nên chênh lệch theo thời gian chưa chứng minh là do LSTM.
Chạy lại: `tools/low_accident_features.py`, `tools/low_accident_compare.py`, `tools/lost_auc_blame.py`.
