# Bàn giao ngữ cảnh (cập nhật 2026-12-30, theo commit `35c6165`)

Nhánh làm việc: `colab-setup` (không phải `main`). Quy tắc làm việc: `CLAUDE.md`. Bản nháp bài báo và bảng kết quả đầy đủ: `README.md`. Dữ liệu: `docs/DATA.md`.

## 1. Mục tiêu
Bài báo về phát hiện tai nạn giao thông online từ camera hành trình. Câu hỏi chính: **có cần pretrain video quy mô lớn không?**
Mốc đặt ra là 86-88 AUC trên DoTA, ngang Simple-TAD. **Run A đã vào khoảng này** (86.29 ở t>=15, 87.13 ở t>=4), khởi tạo ngẫu nhiên, ảnh 112 px.

## 2. Kết quả hiện có
Online, không làm mượt, mỗi model một seed. DADA-2000 là zero-shot, **chưa kiểm tra trùng** với DoTA.

| Model (từ đầu, 112 px) | Tham số | DoTA test t>=4 | pm_auc | DoTA test t>=15 | DADA AUC / pm |
|---|---|---|---|---|---|
| **Run A**: Conv-Swin 16 frame, DoTA + CAP (`oneshot/dota_cap`) | 14.57M | **87.13** | **84.14** | **86.29** | **84.47 / 81.17** |
| **Run B**: như A, chỉ DoTA (`oneshot/dota`) | 14.57M | 85.96 | 83.11 | 85.11 | 83.13 / 79.97 |
| Conv-Swin 4 frame + LSTM (`2_lstm_v2_20ep`) | 16.81M | 84.36 | 78.98 | 82.85 | 79.73 / 76.30 |
| Conv-Swin 4 frame + SG-SlotSSM (`2_slots_v2_20ep`) | 15.82M | 83.87 | 78.89 | 82.56 | 79.36 / 76.18 |
| R(2+1)D-18, 8 frame, công thức cũ | 31.30M | 82.91 | 79.00 | 81.79 | 79.29 / 76.24 |
| `2_lstm_16` | 14.25M | 81.61 | 77.81 | 80.77 | 76.89 / 73.82 |

- Simple-TAD công bố (t>=15, 224 px): VideoMAE-S 83.7, DAPT-S 86.4, DAPT-B 87.9, DAPT-L 88.4. DADA: VideoMAE-S 83.7, DAPT-S 84.3.
- Run A ở t>=15 có khoảng tin cậy 95% [85.4, 87.1] (bootstrap theo video, 300 lần): nói "ngang DAPT-S" được, chưa vượt DAPT-B/L.
- Thêm CAP (A so với B, t>=15): +1.18, khoảng tin cậy [+0.8, +1.6]. Khoảng này chưa tính dao động giữa các seed.
- Nhãn `accident_id` của Simple-TAD và nhãn MOVAD cho cùng 86.29 ở t>=15.
- Val của run A: 88.20 / pm 85.70 / t>=15 87.48 (epoch 37). Run B: 86.91 / 84.34 (epoch 32). Sau đỉnh cả hai overfit nhẹ, và được dừng ở epoch 60 và 63.
- Test đã dùng cho các model trong bảng. **Không chỉnh thêm theo test.**

## 3. Run A gồm những gì
- `oneshot/model.py`: 2 tầng conv + 2 tầng Video Swin có attention causal. Vào 16 frame ở 10 FPS, ra 8 điểm online; điểm k chỉ thấy frame 0..2k+1.
- Loss một giai đoạn (`oneshot/losses.py`): nhãn frame, xếp hạng trong cùng video, vị trí tai nạn (học từ box DoTA, lúc test không cần box), ego, tái tạo patch bị che.
- 80 epoch theo lịch, EMA, 16.000 cặp cửa sổ mỗi epoch, khoảng 0.23 giờ/epoch trên một RTX 5060 Ti. Chọn checkpoint theo val `auc_movad`.
- Dữ liệu: 2.947 video DoTA train + 3.033 clip CAP-DATA. CAP đã lọc trùng với toàn bộ DoTA và DADA test (`docs/DATA.md` mục 5).
- **Chưa ablate** từng loss, nên chưa biết phần nào đem lại lợi ích.

## 4. Việc đang dở
**Kế hoạch và thứ tự chạy mới nhất: `docs/ABLATION_PLAN.md` (người dùng chốt 2026-12-30), thay cho "Thứ tự đề xuất" bên dưới. Chưa run nào trong đó được phép chạy: hỏi trước từng run.**

Trạng thái dưới đây lấy từ log trên git. **Chưa rõ các run này còn chạy trên server hay không**: hỏi người dùng hoặc kiểm tra `tmux ls`, `nvidia-smi` và log trước khi khởi động, để không chạy trùng.

| Run | Trả lời câu hỏi | Trạng thái trong log | Lệnh |
|---|---|---|---|
| `r2p1d_cap`: R(2+1)D-18 (33.26M), công thức của run A | Transformer hay công thức train tạo ra kết quả? | Xong epoch 0-15 trên 80. Dừng ngày 21/12, khởi động lại 24/12 15:49, sau đó không có log | `./oneshot/run_r2p1d.sh 0` |
| `control_r2p1d_k400`, `control_r2p1d_k400_lr1e-4`: như trên, thân mạng từ Kinetics-400 | Pretrain thêm được bao nhiêu? | Có code, chưa có kết quả trên git | `./oneshot/run_control.sh <gpu> [tên]` |
| `dota_cap_s2`: run A, seed 43, dừng ở epoch 50 | Dao động giữa các seed? | Chưa xong epoch nào | `./oneshot/run_seed2.sh 1` |

**R(2+1)D đang cao hơn Conv-Swin ở cùng epoch (val):**

| Epoch | Run A: AUC / pm | `r2p1d_cap`: AUC / pm |
|---|---|---|
| 8 | 83.56 / 80.20 | 85.69 / 82.74 |
| 12 | 85.63 / 82.60 | 86.60 / 83.99 |
| 15 | 86.28 / 83.22 | **87.25 / 84.76** |
| đỉnh | **88.20 / 85.70** (epoch 37) | chưa biết |

Nó có thể ngang hoặc vượt run A, nên **chưa được viết là kết quả tốt nhờ transformer**. Luận điểm "không cần pretrain, công thức train là chính" không phụ thuộc vào việc này.

Thứ tự đề xuất (của Claude, chưa được duyệt): `r2p1d_cap`, rồi control Kinetics, rồi seed 43, sau đó mới ablation các loss. Ước tính theo tốc độ đã đo, mỗi run một GPU:
- `r2p1d_cap`: 0.38 giờ/epoch, còn khoảng 24 giờ nếu chạy đủ 80 epoch.
- Control Kinetics: khoảng 30 giờ mỗi bản nếu đủ 80 epoch (giả định cùng tốc độ).
- Seed 43: khoảng 12 giờ.

Lưu ý khi chạy:
- Chạy tiếp cần `checkpoints/last.pth` trên server; không có thì script train lại từ đầu.
- `docs/DATA.md` (25/12) ghi trước khi tạm xóa `data/`. Kiểm tra bằng `python tools/data_manifest.py check`; thiếu thì dựng lại theo file đó.
- Control Kinetics là ngoại lệ duy nhất được dùng trọng số pretrained, người dùng cho phép ngày 24/12, chỉ để đối chứng. Chọn giữa hai learning rate trên val.
- Xong thì chấm test một lần cho model cuối: `python -m oneshot.train --config <config> --eval test`, rồi `python -m oneshot.eval_dada --run <thư mục run>`.

## 4b. Run A và R(2+1)D ở 224 px (người dùng yêu cầu 2026-12-30, chạy trên Colab)
Trạng thái: **run A 224 đang train trên Colab A100 từ 2026-12-30** (22 phút/epoch, tự dừng sau 10 giờ ở khoảng epoch 26, chạy lại cell để train tiếp); R(2+1)D 224 chưa train. Khởi tạo ngẫu nhiên, giữ nguyên công thức của bản 112; chỉ đổi cỡ ảnh, cache và số lần tích lũy gradient (vẫn 32 video mỗi lần cập nhật).

| | Config | Colab (GPU 40 GB) | RTX 5060 Ti 16 GB |
|---|---|---|---|
| Run A 224 | `oneshot/configs/dota_cap_224.yaml` | `colab/oneshot224_a.sh`, tích lũy 2 | `./oneshot/run_224.sh a <gpu>`, tích lũy 4 |
| R(2+1)D 224 | `oneshot/configs/r2p1d_cap_224.yaml` | `colab/oneshot224_r2p1d.sh`, tích lũy 4 | `./oneshot/run_224.sh r2p1d <gpu>`, tích lũy 8 |

- Khác biệt kèm theo: BatchNorm tính trên ít cửa sổ hơn bản 112 (trên Colab là một nửa, ở cả hai model).
- Dữ liệu: `docs/DATA.md` mục 7. Trên Colab chạy `colab/setup_data224.sh` (máy CPU) trước.
- Chỉ chấm val. Mốc so: run A 112 đạt 88.20 / pm 85.70 / t>=15 87.48.

## 5. Đã học được gì
**Memory** (bảng đầy đủ trong `README.md`):
- Trên encoder 16 frame, SG-SlotSSM không thêm gì. Run A test: 87.05 / pm 84.21, không memory là 87.13 / 84.14. Run B trên DADA còn giảm 1.4 AUC.
- Các biến thể khác trên run A cũng không có lợi trên val: chuỗi 128, LSTM, train chung (`mem/direct`), hai giai đoạn (`mem/lpft`, dừng sớm).
- Trên encoder 4 frame, slot không hơn LSTM (83.87 so với 84.36 trên test).
- Phần lớn AUC mà memory thêm cho model cửa sổ ngắn đến từ vị trí thời gian. Phân tích VAD-JEPA: `docs/memory_gain/REPORT.md`.

**Zoom vào vùng nghi có tai nạn** (`zoom_A`, run A đóng băng): không có lợi trên val (pm cao nhất 85.73, run A 85.70).

**Ảnh 224** (R(2+1)D công thức cũ, chỉ val, dừng ở epoch 13): t>=15 83.96 so với 82.80, pm 81.53 so với 80.13. Chưa thử 224 với công thức của run A. Code: `scripts/r2plus1d_224.sh`.

**Không làm lại:** memory trên run A hoặc run B; zoom kiểu `zoom_A`; GRU/LSTM trên feature R(2+1)D cũ đã đóng băng; so sánh với quá khứ (lag); memory "ghi-giữ-nhả"; train Conv-Swin 4 frame lâu hơn; `2_lstm` với `pad_start: true` (số 0.8395 bị thổi lên do nhận ra đầu video, thực chất 0.790).

## 6. Không có trên git
| Thứ | Lấy ở đâu |
|---|---|
| DoTA, DADA-2000 test, CAP-DATA | Dựng lại theo `docs/DATA.md` |
| Checkpoint trong `outputs/oneshot/*/checkpoints/` (run A, run B, `r2p1d_cap`) | Không có trên git hay laptop; tìm trên server đã train. **Nên sao lưu run A** |
| `1_hybrid_more`, `2_lstm_16` `best.pth` | Google Drive `VAD/outputs/movad_scratch/<tên>/checkpoints/` |
| R(2+1)D 112 công thức cũ, `best.pth` (376 MB) | Laptop: `Downloads/outputs/r2plus1d_scratch/checkpoints/` |
| R(2+1)D 224 | Google Drive `VAD/outputs/r2plus1d_224/checkpoints/` |
| Điểm số VAD-JEPA | `bash docs/memory_gain/scripts/fetch_hf_scores.sh` |
| Repo tham khảo | https://github.com/Anshler/vad-jepa , https://github.com/tue-mps/simple-tad ; clone vào `third_party/ext_*` (git bỏ qua) |

Split 2.947 train / 328 val / 1.402 test có trong git: `outputs/time_vad_scratch/splits/`.
Server: Linux, 2x RTX 5060 Ti 16 GB, 32 CPU, Torch 2.14.0+cu130.

## 7. Bản đồ code
- `oneshot/`: **code chính hiện nay.** `train.py` (train, `--bench`, `--eval`), `model.py`, `r2plus1d.py`, `data.py`, `losses.py`, `eval_dada.py`; memory: `mem_train.py`, `memory.py`, `eval_mem.py`; `zoom.py`; `kinetics.py` (chỉ cho control). Test: `tests.py`, `mem_tests.py`, `zoom_tests.py`, `kinetics_tests.py`.
- `movad_scratch/`: Conv-Swin 4 frame + LSTM hoặc slot. `metrics.py` là thước đo chung.
- `src/`: R(2+1)D công thức cũ, `cross_eval.py` (DADA), `stream/metrics.py` (`auc`, `pm_auc`, `paired_bootstrap`), `jpeg_cache.py` (cache nén).
- `tools/`: tải dữ liệu, tạo cache, lọc trùng CAP, `data_manifest.py`.
- `src/vmae/`, `src/timevad/`, `colab/`: các hướng trước, không cần cho việc hiện tại.
- `outputs/oneshot/<run>/`: `logs/epoch_metrics.csv`, `reports/test_metrics.json`, `dada/metrics_test.json`, `predictions/`.
- `outputs/time_vad_scratch/reports/`: tổng quan tài liệu, phân tích lỗi, phân tích TIME-VAD (94.44 đến từ lỗi chỉ số nhãn khi đánh giá).

## 8. Lưu ý khi báo cáo số
- So với Simple-TAD là so qua bài báo: họ dùng ảnh 224, ta 112. Các điểm chưa rõ về cách họ đánh giá nằm ở mục Caveats của `README.md`.
- Simple-TAD không phát hành điểm từng frame, chỉ có trọng số. `tools/score_simpletad.py` chấm lại các model đó trên DoTA test và so theo cặp (AUC, `pm_auc`, t>=15); đã kiểm tra khớp code của họ trên 1 video, **chưa chạy đủ 1.402 video**. Chỉ dùng `pm_auc` của họ khi AUC công bố được tái tạo.
- Code của Simple-TAD giữ checkpoint có AUROC cao nhất trên `val_split.txt`, tức chính 1.402 video test (`datasets_frame.py` dòng 216-222, `run_frame_finetuning.py` dòng 681); mình chọn trên val riêng.
- Run A có thêm CAP; so với model chỉ dùng DoTA thì lấy run B.
- 1.399/1.402 video test DoTA có chung nguồn YouTube với train (đặc điểm của split chính thức).
- Chỉ dùng số thứ tự frame, không cần ảnh, đã được khoảng 0.75-0.78 AUC trên DoTA: luôn kèm `pm_auc`.
- MOVAD và VAD-JEPA có vẻ chọn checkpoint trên tập test; mình chọn trên val.
- `causality_audit.md` dòng 35 ghi sai: MOVAD pretrain trên Something-Something v2, không phải Kinetics.
