# Thang thí nghiệm v2 (chưa chạy)
Lệnh chung: `python -m src.stream.train --config configs/stream_v2.yaml --set output_dir=outputs/stream_v2/<tên> <tham số>`

| Bước | Tên | Tham số thêm |
|---|---|---|
| 0 | s0_encoder | (mặc định) |
| 1 | s1_memory | `model.memory=true` |
| 2 | s2_offline | `model.memory=true model.bidirectional=true model.causal_encoder=false` |
| 3 | s3_region | `model.memory=true model.region=true`; bản có bbox thêm `loss.region=0.5` |
| 4 | s4_phase | bước 3 + `model.gru=true model.phases=3 loss.rank_boundary=0.5 loss.rank_position=0.5` |
| 5 | s5_distill | bước 4 + `loss.distill=1.0 train.teacher=<thư mục bản bước 4 hai chiều>` |

So hai bước: `python tools/compare_runs.py <base.csv.gz> <new.csv.gz>`. Giữ thành phần khi cận dưới của khoảng 90% lớn hơn 0.
Bước đầu tiên thất bại thì các bước sau bỏ thành phần đó. Test chỉ chấm một lần: `--config <out>/config.yaml --eval test`.
