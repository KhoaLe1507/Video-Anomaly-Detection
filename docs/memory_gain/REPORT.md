# Vì sao memory giúp VAD-JEPA nhiều nhưng giúp encoder của mình ít

Ngày phân tích: 2026-12-18. `pm_auc` = AUC so khớp vị trí (chỉ so frame tai nạn với frame bình thường ở cùng chỉ số thời gian). Drift = tương quan giữa điểm số và thời gian trên các frame trước tai nạn; cao nghĩa là model dựa nhiều vào vị trí.

## 1. Điểm test DoTA do VAD-JEPA công bố, tính lại (t >= 4)

| Model | AUC | pm_auc | Drift | AUC t>=15 |
|---|---|---|---|---|
| Encoder-only | 81.52 | 78.04 | 0.18 | 80.85 |
| LSTM VCL 8 | 83.30 | 79.43 | 0.23 | - |
| LSTM VCL 64 | 85.12 | 82.15 | 0.24 | 84.48 |
| SlotSSM VCL 64 | 84.70 | 81.43 | - | - |
| SG-SlotSSM top-k 16, VCL 64 | 85.72 | 81.74 | - | - |
| SG-SlotSSM top-k 4, VCL 64 | 86.61 | 82.43 | 0.49 | 85.44 |

- LSTM VCL 8 -> 64: pm +2.73 [2.22, 3.23], là lợi ích thật.
- SG-SlotSSM top-k 4 so với LSTM 64: AUC +1.49 nhưng pm chỉ +0.27 [-0.13, +0.68]; phần hơn chủ yếu do vị trí.
- LSTM trên encoder đóng băng, VCL 8 / 28 / 64: AUC 74.1 / 75.1 / 75.5; pm 70.4 / 72.1 / 72.5.
- Checkpoint "best epoch" của họ có vẻ được chọn trên tập test.

## 2. Model của mình và MOVAD (test DoTA, t >= 4)

| Model | Tham số | AUC | pm_auc | AUC t>=15 | DADA |
|---|---|---|---|---|---|
| R(2+1)D-18 (encoder-only) | 31.30M | 82.91 | 79.00 | 81.79 | 79.29 |
| 2_lstm_16 (Conv-Swin + LSTM) | 14.25M | 81.61 | 77.81 | 80.77 | 76.89 |
| MOVAD v4_2 | - | 82.17 | 78.66 | - | - |

1_hybrid_more (encoder-only) chỉ có số val: AUC 80.91, pm 78.27, t>=15 80.72. Không so trực tiếp với số test.
MOVAD Table 1: Swin chỉ short-term 74.46, đủ memory 79.21 (pretrain SSv2, 320x240).

## 3. Thử nghiệm CPU: GRU trên feature R(2+1)D đóng băng (val, 328 video)

| Cấu hình | AUC | pm_auc |
|---|---|---|
| Hẹp (PCA 64, GRU 128), không memory | 82.24 | 78.73 |
| Hẹp, 16 bước | 85.17 | 78.54 |
| Hẹp, 32 bước | 85.79 | 79.17 |
| Hẹp, 64 bước | 83.99 | 79.25 |
| Rộng (PCA 256, GRU 256), không memory | 81.46 | 78.18 |
| Rộng, 16 bước | 85.42 | 78.92 |
| Rộng, 64 bước | 83.47 | 78.30 |

- Hẹp 16 -> 64: pm +0.65 [-0.04, +1.36]. Rộng 16 -> 64: pm -0.69 [-1.64, +0.22].
- Rộng 16 bước so với không memory: pm +0.97 [0.21, 1.76].
- AUC thường tăng nhiều hơn, nhưng chủ yếu do vị trí (drift 0.54-0.75 ở bản hẹp, so với 0.34 khi không memory).

## 4. Kết luận

**Đã đo:** trên feature đóng băng này, memory thêm tối đa khoảng +1 pm_auc. Số bước ít và feature hẹp không phải nguyên nhân chính.

**Suy luận, chưa chứng minh:** (a) encoder train có giám sát đã bỏ bớt thông tin về cảnh mà memory cần; (b) thông tin cần thiết đã nằm sẵn trong cửa sổ 8 frame.

**Chưa thử:** encoder và memory train chung ngay từ đầu trên chuỗi dài (cần GPU); SG-SlotSSM trên encoder của mình.

**Hệ quả:** muốn đạt 86-88 thì ưu tiên nâng encoder (224x224, 16 frame, có thể tự pretrain). Ước lượng thô: encoder-only cần khoảng 84.3-85.8 AUC val (t>=15) để bản cuối đạt 86 trên test.

## 5. Chạy lại
Chạy từ thư mục gốc của repo.
```bash
bash docs/memory_gain/scripts/fetch_hf_scores.sh
python docs/memory_gain/scripts/memory_gain.py . outputs/external/memory_gain/hf_eval
python docs/memory_gain/scripts/paired.py . outputs/external/memory_gain/hf_eval
```
- Hai lệnh cuối cần annotation DoTA; `memory_gain.py` cần thêm điểm MOVAD `outputs/external/movad/v4_{1,2}.csv.gz`, không có trên git (tạo bằng `tools/movad_release_scores.py`).
- Mục 3 (`run_len.sh`, `run_wide.sh`, rồi `len_compare.py .`, `wide_compare.py .`) cần feature đóng băng tạo bằng `tools/whr_extract.py` và `tools/whr_prepare.py`, cùng các run `frame_*`, `gru_*` (32 bước) tạo bằng `tools/whr_probe.py`. Không có file nào trong số này trên git.
- Bản `.sh` ở đây đã đổi sang đường dẫn tương đối, chưa chạy lại từ đầu sau khi đổi.
