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

## 4. Việc tiếp theo: Conv-Swin + SG-SlotSSM, chạy trên server (người dùng chốt 2026-12-20)
Memory là bản tự viết bằng PyTorch theo ý tưởng của VAD-JEPA (`movad_scratch/slots.py`), nhỏ hơn bản gốc: 16 slot x 256, 2 tầng, top-k 4.
Encoder và memory train chung trên chuỗi 60 frame, gradient đi qua cả chuỗi. Đã qua test CPU, **chưa chạy trên GPU**.

| Config | Khác gì | Trả lời |
|---|---|---|
| `2_slots_v2` (chạy đầu tiên) | slot đọc tầng 3 + tầng 4 của Swin, cộng phần thay đổi giữa hai nửa cửa sổ | Thiết kế đạt bao nhiêu? |
| `2_lstm_v2` | LSTM đọc đúng các token đó | Có phải nhờ slot? |
| `2_slots_v2_s4` | slot chỉ đọc tầng 4 | Có phải nhờ tầng 3 còn giữ vùng ảnh? |

Cả ba giữ lớp phân loại theo frame của `1_hybrid_more`; memory chỉ cộng thêm vào logit, bắt đầu từ 0. Log mỗi epoch in kèm `frame classifier alone`.

Cần có: `data/DoTA/cache_128` và `outputs/movad_scratch/1_hybrid_more/checkpoints/best.pth` (Drive `VAD/outputs/movad_scratch/1_hybrid_more/checkpoints/`).
```bash
python -m movad_scratch.tests.test_all
CUDA_VISIBLE_DEVICES=0 python -m movad_scratch.train --config movad_scratch/configs/2_slots_v2.yaml --bench     # tốc độ, VRAM
CUDA_VISIBLE_DEVICES=0 bash movad_scratch/run.sh 2_slots_v2      # trong tmux; chạy lại cùng lệnh để train tiếp
CUDA_VISIBLE_DEVICES=1 bash movad_scratch/run.sh 2_lstm_v2
```
Thiếu VRAM: thêm `train.batch_size=2 train.accumulate=2` (dùng cho cả ba bản).
Mốc trên val (t>=4 / pm / t>=15): encoder 80.91 / 78.27 / 80.72; LSTM 16 bước 82.44 / 78.95 / 81.97. Không chấm test.

### Kết quả R(2+1)D 224 (xong 2026-12-19, chỉ val, 1 seed)
Epoch 10: AUC t>=15 **83.96** (112 px: 82.80), pm 81.53 (80.13); mức tăng pm +1.45, khoảng tin cậy 90% [+0.2, +2.7]. Đạt cả hai mốc nên giữ 224.
Trung bình epoch 8-12: 83.5 so với 82.2. Checkpoint ở Drive `VAD/outputs/r2plus1d_224/checkpoints`. Dừng ở epoch 13 vì hết CU. Chưa chấm test.

## 4b. Đã xong: cách chạy R(2+1)D 224
**Train R(2+1)D-18 ở 224x224 TỪ ĐẦU, chỉ encoder, không memory.** Người dùng đã đồng ý train và chọn **chạy trên Colab**: `colab/setup_cache256.sh` (máy CPU) rồi `colab/train224.sh` (A100), khởi động bằng `colab/run_in_kernel.py`. Trước khi chạy ở nơi khác, hỏi người dùng để không chạy trùng. Các bước dưới đây là **phương án dự phòng trên server**. Trạng thái: code xong, **chưa có cache, chưa chạy trên GPU, chưa train**.

**Câu hỏi của thí nghiệm:** chỉ tăng ảnh từ 112 lên 224 thì encoder có mạnh lên rõ không?

### Các bước
1. **Kiểm tra máy:** `nvidia-smi`, `nproc`, `free -g`, `df -h`, `python -c "import torch; print(torch.__version__, torch.cuda.device_count())"`. Cài theo `requirements.txt` nếu thiếu.
2. **Dữ liệu:** cần `data/DoTA/dota/frames` và `data/DoTA/dataset` (annotation). Tìm trên máy trước, vì bản 112 từng train ở máy Linux này. Nếu không có thì tải theo `docs/SETUP.md` bước 1 (khoảng 55 GB, cần token Kaggle).
   - Ổ đĩa: khoảng 59 GB zip + 60 GB frame + 94 GB cache, tức 215 GB lúc cao nhất. Xóa zip sau khi giải nén thì còn khoảng 155 GB. Hỏi người dùng trước khi xóa gì.
   - Nên để cache trên SSD/NVMe: lúc train đọc ngẫu nhiên khoảng 100 MB/s trở lên.
3. **Tạo cache** (chạy lại được nếu bị ngắt, có kiểm tra đủ video ở cuối):
   ```bash
   bash scripts/r2plus1d_224.sh cache
   ```
4. **Đo tốc độ và VRAM**, vài phút:
   ```bash
   bash scripts/r2plus1d_224.sh bench
   ```
   Báo kết quả cho người dùng. Ước tính là khoảng 1.2 giờ/epoch. Nếu trên khoảng 1.6 giờ/epoch, hết VRAM, hoặc chờ dữ liệu trên 10% thì xử lý hoặc hỏi lại trước khi train.
5. **Train trong tmux**, bị ngắt thì chạy lại đúng lệnh này:
   ```bash
   tmux new -s r224 'bash scripts/r2plus1d_224.sh train'
   ```
   Kiểm tra log sau 1-2 phút. Ước tính khoảng 13 giờ nếu dừng sau 11 epoch, 18 giờ nếu 15 epoch; tối đa 24 giờ.
6. **So sánh trên val**, rồi báo người dùng và dừng lại chờ quyết định:
   ```bash
   bash scripts/r2plus1d_224.sh compare
   ```
   Sau đó commit log, báo cáo và dự đoán val (không commit checkpoint hay cache).

### Chi tiết
- Config `configs/r2plus1d_224.yaml` giữ nguyên công thức của bản 112; chỉ đổi ảnh 224, batch 16 x 4 lần tích lũy (batch tổng vẫn 128) và **không chấm test** (`eval.test: false`). Khác biệt kèm theo: BatchNorm tính trên 16 clip thay vì 64. Nếu chỉ có 1 GPU, script tự đổi sang tích lũy 8 lần.
- Ước lượng trên 2x RTX 5060 Ti: bản 112 mất 0.30 giờ/epoch, nên 224 khoảng 1.2 giờ/epoch. Giới hạn 24 giờ và early stopping 6 epoch giữ nguyên. Bản 112 đạt đỉnh ở epoch 4 rồi overfit.
- Vì sao 224: Simple-TAD cũng dùng 224; 384 (VAD-JEPA) tốn khoảng 12 lần so với 112, 640x480 (MOVAD) khoảng 24 lần.
- Vì sao train từ đầu, không train tiếp từ checkpoint 112: một lần chạy, kết quả dễ giải thích.

- Xử lý ảnh: cache ép cả khung 1280x720 về 256x256; train cắt ngẫu nhiên 50-100% diện tích, val dùng cả khung. Simple-TAD cũng ép thẳng về 224 khi test, nhưng khi train **không crop** mà thêm viền ngẫu nhiên (khoảng 58% clip). Crop có thể cắt mất chỗ tai nạn (suy luận, chưa đo). Không đổi trong lần chạy này.

**Mốc so sánh trên val (bản 112, nhãn của `src.train`):** AUC t>=15 82.8; pm_auc t>=4 80.0. `compare` tự tính cả hai bản trên cùng frame. (Số 83.1 ở mục 2 dùng nhãn của MOVAD, đừng so với log train.)

| Kết quả trên val | Làm tiếp |
|---|---|
| AUC và pm_auc đều tăng từ 1 điểm trở lên | Giữ 224, ghép LSTM, train chung 60 bước |
| Tăng ít hơn hoặc không tăng | Về 112: LSTM 60 bước train chung, rồi nghiên cứu feature |

Mốc 1 điểm do Claude đề xuất. Nếu sát mốc thì chạy thêm seed.

**Để sau, chưa duyệt:**
- `2_lstm_16` với `data.seq_len=60` (Conv-Swin, train chung, `pad_start: false`). Bản 32 bước cũ (`2_lstm`) bị lỗi nhận ra đầu video nên không dùng để kết luận.
- Nghiên cứu feature nào giúp memory: giữ LSTM, đổi thứ encoder học (chỉ nhãn; thêm box; thêm loại tai nạn/ego; thêm dự đoán feature tương lai kiểu JEPA), đo pm_auc có và không có memory.
- Thay random crop bằng viền ngẫu nhiên kiểu Simple-TAD; trước đó dùng box của DoTA đếm xem crop cắt mất tai nạn bao nhiêu lần (chạy được trên CPU).
- Cửa sổ 16 frame; giữ tỉ lệ 16:9; SG-SlotSSM (chưa code, phải có LSTM cùng độ dài để đối chứng).

**Không làm lại:** GRU 16/32/64 bước hoặc feature rộng hơn trên encoder đóng băng; train Conv-Swin 4 frame 112 lâu hơn; lag; memory ghi-giữ-nhả; `2_lstm` với `pad_start: true`.

## 5. Không có trên git, cần chuẩn bị trên server
**Tải lại và dựng lại DoTA, DADA-2000, CAP-DATA (kèm cách lọc trùng): `docs/DATA.md`.**

| Thứ | Lấy ở đâu |
|---|---|
| Frame DoTA, annotation, `cache_128` (khoảng 22 GB) | Các lệnh trong `docs/SETUP.md`; `cache_128.tar` có trên Google Drive `VAD/data/` |
| R(2+1)D 112 `best.pth` (376 MB), không cần cho bản 224 | Laptop: `Downloads/outputs/r2plus1d_scratch/checkpoints/`; đặt vào `outputs/r2plus1d_scratch/checkpoints/` |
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
