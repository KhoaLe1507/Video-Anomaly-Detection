# Bàn giao ngữ cảnh (tính đến 2026-12-19)

Nhánh làm việc: `colab-setup` (không phải `main`). Quy tắc làm việc: `CLAUDE.md`.

## 1. Mục tiêu
Bài báo về phát hiện tai nạn giao thông từ camera hành trình, câu hỏi chính: **có cần pretrain video quy mô lớn không?** Người dùng muốn ghép encoder train from scratch của mình với memory kiểu VAD-JEPA (SG-SlotSSM), **mục tiêu 86-88 AUC** trên DoTA, ngang Simple-TAD. Đây là mục tiêu, chưa có kết quả nào chứng minh.

## 2. Kết quả hiện có

| Model | Tham số | DoTA test t>=4 | pm_auc | DoTA test t>=15 | DADA-2000 (zero-shot) |
|---|---|---|---|---|---|
| R(2+1)D-18, cửa sổ 8 frame, không memory | 31.30M | **82.91** | 79.00 | **81.79** | **79.29** (pm 76.24) |
| `2_lstm_16`: Conv-Swin 4 frame + LSTM 2 tầng, 16 bước | 14.25M | 81.61 | 77.81 | 80.77 | 76.89 (pm 73.82) |

- Trên 1,376 video chung với MOVAD (640x480, 82.17): `2_lstm_16` đạt 81.49, chênh -0.7, khoảng tin cậy [-1.5, +0.1]; R(2+1)D đạt 82.82.
- `1_hybrid_more` (Conv-Swin, không memory), **chỉ có val**: 80.91 / pm 78.27 / t>=15 80.72. Thêm LSTM (`2_lstm_16`) trên val: 82.44 / pm 78.95 / t>=15 81.97.
- R(2+1)D trên val: 83.74 / pm 80.0 / t>=15 83.1.
- Simple-TAD công bố (t>=15): DAPT-S 86.4, B 87.9, L 88.4.
- Test đã dùng cho hai model ở bảng trên. Không chỉnh thêm theo test.

**Đừng dùng số 0.8395 của `2_lstm`**: nó được thổi lên vì LSTM nhận ra lúc video bắt đầu qua các bản sao của frame 0. Bỏ mẹo đó còn 0.790. Đã sửa bằng `pad_start: false`.

## 3. Đã học được gì về memory
Chi tiết: `docs/memory_gain/REPORT.md`.
- Ở VAD-JEPA, LSTM với chuỗi dài (VCL 64) có lợi ích thật: pm +4.1 so với encoder-only.
- SG-SlotSSM top-k 4 hơn LSTM cùng độ dài +1.49 AUC nhưng chỉ +0.27 pm_auc (khoảng tin cậy chứa 0). Phần hơn **chủ yếu do vị trí thời gian**.
- Trên feature R(2+1)D đóng băng của mình, memory thêm tối đa khoảng **+1 pm_auc**, dù 16 hay 64 bước, feature hẹp hay rộng. Vậy "LSTM ít bước quá" không phải nguyên nhân chính.
- Suy luận, chưa chứng minh: encoder giám sát đã bỏ bớt thông tin về cảnh, hoặc thông tin cần thiết đã nằm trong cửa sổ ngắn.
- Memory vật thể "ghi-giữ-nhả" đã **thất bại** theo tiêu chí đặt trước (`outputs/time_vad_scratch/reports/proposed_method_whr.md`). So sánh với quá khứ (lag) cũng không có lợi ích thật (`lag_probe.md`).

## 4. Hướng tiếp theo (đề xuất, CHƯA được duyệt)
1. **Nâng encoder trước.** Ước lượng thô: encoder-only cần khoảng 84.3-85.8 AUC val (t>=15) để bản cuối đạt 86 trên test.
   - Ảnh 224x224 (mốc đầu tiên), sau đó cửa sổ 16 frame.
   - Trọng số không phụ thuộc kích thước ảnh nên có thể train tiếp từ checkpoint 112, nhưng vẫn phải train: vật thể to hơn, thống kê BatchNorm khác. Nên so với bản train từ đầu trên val.
   - Cần `cache_256` (khoảng 94 GB): `python tools/build_cache.py --out data/DoTA/cache_256 --size 256 --workers 8`. Kiểm tra ổ đĩa trước.
   - Có sẵn `movad_scratch/configs/3_lstm_224.yaml`, nhưng nó bắt đầu từ `2_lstm` (bản bị lỗi mẹo đầu video, `pad_start` mặc định true); phải đổi `train.init` và `data.pad_start`.
2. **Sau đó mới ghép memory**, train chung với encoder trên chuỗi dài. SG-SlotSSM chưa được code trong repo này. Luôn có bản LSTM cùng độ dài để đối chứng.
3. Tự pretrain trên video không nhãn: lần MAE ViT-S trước chỉ đạt khoảng 0.778 val (`outputs/videomae_s_mae/reports/gate_decisions.md`).

**Việc đầu tiên trên server:** kiểm tra mục 5, rồi hỏi người dùng muốn bắt đầu hướng nào. Không tự train.

## 5. Không có trên git, cần chuẩn bị trên server
| Thứ | Lấy ở đâu |
|---|---|
| Frame DoTA, annotation, `cache_128` (khoảng 22 GB) | Các lệnh trong `README.md`; `cache_128.tar` có trên Google Drive `VAD/data/` |
| R(2+1)D `best.pth` (376 MB) | Laptop: `Downloads/outputs/r2plus1d_scratch/checkpoints/`; đặt vào `outputs/r2plus1d_scratch/checkpoints/` |
| `1_hybrid_more`, `2_lstm_16` `best.pth` | Chỉ ở Google Drive: `VAD/outputs/movad_scratch/<tên>/checkpoints/`; đặt vào `outputs/movad_scratch/<tên>/checkpoints/` |
| Encoder TIME-VAD (381 MB mỗi file) | Laptop: `outputs/time_vad_scratch/encoder_*/checkpoints/`; chỉ cần nếu làm tiếp phần đó |
| DADA-2000 | Drive `VAD/data/` (4 file tar), hoặc `tools/build_dada_cache.py` |
| Điểm số VAD-JEPA | `bash docs/memory_gain/scripts/fetch_hf_scores.sh` |
| Repo tham khảo | https://github.com/Anshler/vad-jepa , https://github.com/tue-mps/simple-tad ; MOVAD và các repo khác: clone vào `third_party/ext_*` (git bỏ qua) |

Split dùng chung (2,947 train / 328 val / 1,402 test video) đã có ở `outputs/time_vad_scratch/splits/`.

Phần cứng đã ghi nhận trước đây là 2x RTX 5060 Ti 16 GB trên máy Linux. Kiểm tra lại bằng `nvidia-smi` và `df -h`. `movad_scratch` chạy trên một GPU; `src.train` hỗ trợ DDP. Bản Torch trong `requirements.txt` dùng CUDA 13.0.

## 6. Bản đồ code và báo cáo
- `src/`: R(2+1)D-18 (train, đánh giá, `cross_eval.py` cho DADA). `src/stream/metrics.py`: `auc`, `pm_auc`, `paired_bootstrap`.
- `movad_scratch/`: Conv-Swin + LSTM, README tiếng Việt, `run.sh` (train rồi chấm val).
- `src/vmae/`: MAE tự pretrain. `src/timevad/`: tái lập TIME-VAD. `src/stream/`: các đầu temporal đã thử.
- `colab/`: chạy trên Colab, không cần khi dùng server.
- `TASK.md`, `TASK2.md`: ràng buộc của hai bài R(2+1)D và VideoMAE.
- `outputs/r2plus1d_scratch/reports/final_report.md`: báo cáo baseline.
- `outputs/movad_scratch/2_lstm_16_test/`, `outputs/cross_dada/`: kết quả test và DADA.
- `outputs/time_vad_scratch/reports/`: `research_plan.md` (4 đóng góp C1-C4), `literature_review.md`, `failure_analysis.md`, `low_accident_frames.md`, `paper_analysis.md` (94.44 của TIME-VAD đến từ lỗi chỉ số nhãn khi đánh giá).

Điều cần nhớ từ phân tích lỗi: khoảng 80% AUC bị mất liên quan đến frame tai nạn bị chấm **quá thấp** (0.3 giây đầu, vật ít chuyển động, vật nhỏ), và tai nạn không liên quan xe quay phim khó hơn rõ rệt.

## 7. Lưu ý khi báo cáo số
- 1,399/1,402 video test DoTA có chung nguồn YouTube với train (đặc điểm của split chính thức).
- `causality_audit.md` dòng 35 ghi sai: MOVAD pretrain trên Something-Something v2, không phải Kinetics.
- MOVAD và VAD-JEPA có vẻ chọn checkpoint trên tập test; mình chọn trên val.
- Ở ngưỡng chọn trên DoTA (0.437), trên DADA R(2+1)D báo nhầm 27.5% frame bình thường: chưa dùng thực tế được.
