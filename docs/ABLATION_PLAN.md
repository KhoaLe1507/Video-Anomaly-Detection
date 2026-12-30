# Kế hoạch thí nghiệm cho bài báo (người dùng chốt 2026-12-30)

**Chưa được phép chạy.** Người dùng duyệt kế hoạch này để lưu lại; **trước mỗi run phải hỏi người dùng**, kèm GPU nào và mất bao lâu.

Luận điểm: phát hiện tai nạn online có cần pretrain không? Kiến trúc Conv-Swin **không** được viết là điểm mới. Tất cả ở 112 px, trên server 2x RTX 5060 Ti.
Giờ GPU là ước tính từ tốc độ đã đo (run A 0,23 giờ/epoch, R(2+1)D 0,38 giờ/epoch).

## Giai đoạn 1: luận điểm có đứng vững không (~54 giờ, 2 GPU)
| GPU | Thứ tự | Run | Giờ | Trạng thái |
|---|---|---|---|---|
| 0 | 1 | `r2p1d_cap`, chạy tiếp từ epoch 16 (cần `last.pth` trên server; mất thì train lại, ~30 giờ) | ~24 | có script |
| 0 | 2 | R(2+1)D từ Kinetics-400, `control_r2p1d_k400_lr1e-4` | ~30 | có script |
| 1 | 1 | Run A chỉ giữ loss nhãn frame | ~9 | chưa có config |
| 1 | 2 | R(2+1)D từ Kinetics-400, `control_r2p1d_k400` | ~30 | có script |

Sau đó dừng lại và quyết định:
- Từ đầu ngang Kinetics: giữ luận điểm "không cần pretrain", sang giai đoạn 2.
- Kinetics hơn hẳn: đổi thành "pretrain thêm X điểm, công thức bù được bao nhiêu". Không giấu kết quả bất lợi.
- Chỉ nhãn frame mà gần bằng run A: loss phụ không quan trọng, bỏ các mục 3-6 bên dưới.
- R(2+1)D vượt run A: cân nhắc lấy nó làm model chính.

## Giai đoạn 2: phần nào của công thức có ích (~78 giờ GPU, ~40 giờ với 2 GPU)
1. Chỉ học nhãn ở bước cuối thay vì cả 8 bước (~9)
2. Bỏ augmentation mạnh (~9)
3. Bỏ recon (~9)
4. Bỏ rank (~9)
5. Bỏ place (~9)
6. Bỏ ego (~9)
7. Hai seed nữa của run A (~24; `dota_cap_s2` là seed 43)

Bản không dùng CAP đã có: run B.

## Giai đoạn 3: chỉ khi giai đoạn 1 rõ ràng
Đường cong 25% / 50% / 100% DoTA, từ đầu so với Kinetics: khi nào thì cần pretrain.

## Việc khác, không cần server
- Run A 224 trên Colab A100: đang chạy từ 2026-12-30, giữ lịch 80 epoch. R(2+1)D 224 chờ kết quả 112 px.
- Chấm lại Simple-TAD bằng `colab/score_simpletad.sh` trên L4 (S trước; tái tạo được AUC công bố mới chạy B, L).
- Khoảng tin cậy theo cặp giữa run A và VAD-JEPA (có sẵn file điểm). Tốc độ và độ trễ.

## Quy tắc
- Ablation giữ lịch learning rate 80 epoch và dừng ở epoch 40 (run A đạt đỉnh ở epoch 37). Chọn trên val, không theo test.
- Val có 328 video: chênh lệch nhỏ hơn dao động giữa các seed thì ghi "không kết luận được". Luôn kèm `pm_auc`.
- Khi so với Simple-TAD, nêu rõ run A dùng thêm 3.033 clip CAP **có nhãn**; run B chỉ dùng DoTA.

## Việc đầu tiên
Trên server: `tmux ls; nvidia-smi; ls -l outputs/oneshot/*/checkpoints/last.pth; tail -n 2 outputs/oneshot/r2p1d_cap/logs/epoch_metrics.csv`. Có kết quả rồi mới viết config và script xếp hàng cho giai đoạn 1, rồi hỏi người dùng.
