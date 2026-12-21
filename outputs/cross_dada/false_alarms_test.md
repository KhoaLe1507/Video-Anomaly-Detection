# Báo động giả trên DADA-2000 test: r2plus1d_scratch (2026-12-17)

Zero-shot từ DoTA, điểm thô (không làm mượt), 1.023 clip, 230.786 frame được chấm, 37,4% là frame tai nạn.

| Ngưỡng | Recall frame tai nạn | Báo nhầm frame bình thường | Clip có báo động trong lúc tai nạn | Clip báo nhầm trước tai nạn |
|---|---|---|---|---|
| 0,437 (chọn trên val DoTA) | 71,2% | 27,5% | 996/1.023 | 277/359 |
| khoảng 0,76 (FPR 5%) | 35,5% | 5% | 836/1.023 | 130/359 |
| khoảng 0,91 (FPR 1%) | 14,9% | 1% | 598/1.023 | 52/359 |

- 359 = số clip có ít nhất 30 frame bình thường được chấm trước tai nạn.
- Precision ở ngưỡng 0,437: 60,7%.
- Ngưỡng 5% và 1% được chọn ngay trên DADA test, chỉ để minh hoạ, không phải ngưỡng dùng được khi triển khai.
- Muốn recall 80% thì báo nhầm 39,2% frame bình thường; recall 90% thì 59,2%.
- Mọi clip DADA test đều có tai nạn; chưa đo trên video lái xe bình thường kéo dài.
