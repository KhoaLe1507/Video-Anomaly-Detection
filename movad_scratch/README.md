# MOVAD-Scratch

Biến thể của **MOVAD** (Rossi et al., *Memory-augmented Online Video Anomaly Detection*, ICASSP 2024, arXiv 2302.10719),
**train hoàn toàn từ khởi tạo ngẫu nhiên trên DoTA**, không dùng trọng số pretrain nào.

**Mục tiêu:** AUC test gần MOVAD gốc, giữ bộ nhớ ngắn hạn (có Video Swin) + bộ nhớ dài hạn (LSTM).

**Trạng thái (2026-12-16):** code đã viết và qua test trên CPU. **Chưa train, chưa có AUC nào của phương pháp này, chưa chạy thử trên GPU.**

## 1. Các mốc cần so

Cùng giao thức MOVAD (frame `t ≥ 4`, nhãn `start ≤ t < end`, 1 góc nhìn), tập test 1.402 video:

| Model | Pretrain | Đầu vào | AUC test |
|---|---|---|---|
| MOVAD, theo paper | Something-Something v2 | 320×240 | 80,09 |
| MOVAD, theo paper | Something-Something v2 | 640×480 | **82,17** |
| R(2+1)D-18 đã train trước đây | không | 112×112, 8 frame | **82,91** (val 83,74) |
| **MOVAD-Scratch** | không | 112 rồi 224 | *chưa có* |

- Dòng R(2+1)D được chấm lại từ điểm từng frame đã lưu: `python -m movad_scratch.metrics outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz`.
  Nó cho thấy DoTA đủ dữ liệu để đạt mức MOVAD mà không cần pretrain. Nó **không** bảo đảm bản có Swin cũng đạt.
- Code MOVAD bỏ các video có số frame không khớp nhãn, nên tập test của họ có thể ít hơn vài video.

## 2. Thiết kế

```
4 frame [t-3 .. t]
  -> Conv (2+1)D stage 1 -> Conv (2+1)D stage 2 -> Video Swin stage 3 -> Video Swin stage 4     bộ nhớ ngắn hạn
  -> pooling 6x6 -> linear 256
  -> LSTM 2 tầng, trạng thái truyền qua cả video                                                bộ nhớ dài hạn
  -> linear -> P(bất thường) của frame t
```

| Thành phần | MOVAD gốc | Bản này | Lý do |
|---|---|---|---|
| Luồng xử lý, RGB, online, 4 frame | | **giữ nguyên** | đặc trưng của phương pháp |
| Frame được chấm | cửa sổ `t-4 .. t-1` (code) | `t-3 .. t` | đúng như paper mô tả; vẫn không dùng tương lai |
| Backbone | Video Swin-B, khoảng 89 M tham số | **conv, conv, Swin, Swin**, 12,5 M | giảm nhu cầu dữ liệu |
| Pooling | 6×6 rồi linear 37,7 M | 6×6, giảm còn 64 kênh, linear 0,6 M | bớt overfit |
| LSTM | 3 tầng × 1024 | 2 tầng × 256 | paper: 2 và 3 tầng chênh 0,02 AUC |
| Đoạn train | 8 frame, tính được 4 bước, `detach` mỗi bước | 32 bước, gradient qua cả đoạn | để LSTM học được nhớ dài |
| Loss | weighted CE trên đầu ra **đã softmax** | weighted CE trên logits | softmax hai lần làm gradient rất nhỏ khi model sai nặng |
| Trọng số lớp | 0,3 / 0,7 cố định | cân bằng ở từng vị trí trong đoạn | để LSTM không ăn điểm nhờ đếm frame |
| Flip | từng frame độc lập (code) | cả đoạn cùng flip | không phá chuyển động |
| Optimizer | SGD 5e-5 | AdamW, warmup + cosine | phù hợp train từ đầu |

**Cơ sở của "conv trước, attention sau":** UniFormer (arXiv 2201.04676, video) và CoAtNet (arXiv 2106.04803, ảnh).
Cách chia này **không phải đóng góp mới**; khi viết báo cáo phải trích dẫn hai bài đó.

Ba bản backbone có cỡ và khối lượng tính tương đương, nên so sánh được với nhau (đo bằng code, cho 1 frame cần chấm):

| Backbone | Tham số cả mạng (chưa LSTM) | GMAC ở 112 | GMAC ở 224 |
|---|---|---|---|
| lai (đề xuất) | 14,25 M | 5,46 | 21,8 |
| toàn conv | 15,12 M | 5,65 | 22,6 |
| toàn Swin | 14,22 M | 5,20 | 20,8 |
| *R(2+1)D-18 cũ, 8 frame* | *31,3 M* | *20,3* | – |

## 3. Các file

| File | Nội dung |
|---|---|
| `model.py` | backbone, LSTM, hàm `step()` để chạy online từng frame |
| `data.py` | cắt đoạn, augment, trọng số lớp |
| `metrics.py` | AUC theo giao thức MOVAD và các chỉ số phụ |
| `train.py` | train, `--resume`, `--bench`, `--eval` |
| `run.sh` | train một config rồi chấm trên val |
| `configs/` | `base.yaml` và từng bước; mỗi file chỉ ghi phần khác `base` |
| `tests/test_all.py` | test trên CPU |

Dùng lại của repo: `src/data.py`, `src/utils.py`, `src/stream/metrics.py`, `tools/build_cache.py`.

## 4. Chuẩn bị

Mọi lệnh chạy từ thư mục gốc của repo (`Video-Anomaly-Detection`).

```bash
pip install -r requirements.txt                     # GPU cần bản torch có CUDA
python tools/build_cache.py --out data/DoTA/cache_128 --size 128 --workers 8     # khoảng 22 GB, chỉ làm một lần
python -m movad_scratch.tests.test_all              # phải in ALL PASSED
```

**Trên Colab:** làm theo `colab/README.md` để mở VM và khôi phục cache, rồi ghi kết quả thẳng lên Drive:

```bash
export OUT_ROOT=/content/drive/MyDrive/VAD/outputs/movad_scratch
tmux new -s movad                                   # rớt SSH thì train vẫn chạy
```

`run.sh` **không tự tắt VM**. Khi xong phải chạy `python colab/stop_self.py` trên VM, hoặc `colab stop -s vad` ở máy.

## 5. Cách train

Luôn đo tốc độ và bộ nhớ trước, mất khoảng một phút, không lưu gì:

```bash
python -m movad_scratch.train --config movad_scratch/configs/1_hybrid.yaml --bench
```

Nếu hết bộ nhớ GPU: giảm `train.batch_size` và tăng `train.accumulate` cùng số lần. Bị ngắt giữa chừng: chạy lại đúng lệnh `run.sh`, nó tiếp tục từ epoch cuối đã lưu.

### Bước 1. Backbone, chưa có LSTM

```bash
bash movad_scratch/run.sh 1_hybrid
bash movad_scratch/run.sh 1_conv
bash movad_scratch/run.sh 1_swin      # tùy chọn: chỉ cần cho bảng ablation
```

So `auc_movad` trên **val**:

| Kết quả | Làm gì |
|---|---|
| lai kém conv không quá 0,01, hoặc hơn conv | dùng bản lai, sang bước 2 |
| lai kém conv hơn 0,01 | phải chọn: giữ Swin, hoặc lấy điểm cao hơn với toàn conv |
| cả hai dưới 0,80 | thử cửa sổ 8 frame cho cả hai (lệnh bên dưới) |

Bước này **chưa cần đạt 82**: chính MOVAD có pretrain mà bỏ LSTM cũng chỉ được 74,46 (với 3 frame). Các ngưỡng trên là quy ước để tiết kiệm GPU, không phải kết quả đo.

```bash
NAME=1_hybrid_nf8 bash movad_scratch/run.sh 1_hybrid model.nf=8 train.batch_size=16 train.accumulate=2
NAME=1_conv_nf8   bash movad_scratch/run.sh 1_conv   model.nf=8 train.batch_size=16 train.accumulate=2
```

### Bước 2. Thêm LSTM, train cả mạng

```bash
bash movad_scratch/run.sh 2_lstm
bash movad_scratch/run.sh 2_no_lstm   # đối chứng: train thêm y hệt nhưng không có LSTM
```

Mọi phần đều được train: backbone với learning rate 3e-5, LSTM và các lớp sau với 3e-4.
**Tác dụng của LSTM = `2_lstm` trừ `2_no_lstm`**, không phải trừ bước 1.

Nếu bước 1 đã chọn toàn conv hoặc 8 frame thì phải ghi lại lựa chọn đó:

```bash
NAME=2_lstm_conv INIT=1_conv       bash movad_scratch/run.sh 2_lstm "model.stages=[conv,conv,conv,conv]"
NAME=2_lstm_nf8  INIT=1_hybrid_nf8 bash movad_scratch/run.sh 2_lstm model.nf=8 train.batch_size=4 train.accumulate=2
```

Mốc tham khảo: model R(2+1)D cũ có val 83,74 và test 82,91. Nếu độ lệch tương tự thì cần **val khoảng 0,83** để test ngang 82,17.

### Bước 3. Tăng lên 224×224, nếu còn cần

```bash
python tools/build_cache.py --out data/DoTA/cache_256 --size 256 --workers 8     # khoảng 94 GB
python -m movad_scratch.train --config movad_scratch/configs/3_lstm_224.yaml --bench
bash movad_scratch/run.sh 3_lstm_224
```

Khối lượng tính gấp 4 lần bước 2. Trong paper, MOVAD tăng từ 80,09 lên 82,17 khi đi từ 320×240 lên 640×480.

### Bước 4. Chấm test, một lần duy nhất

Chỉ chạy khi đã chốt model cuối bằng val:

```bash
python -m movad_scratch.train --config outputs/movad_scratch/2_lstm/config.yaml --eval test
```

Trên Colab, thay `outputs/movad_scratch` bằng `$OUT_ROOT`. Nếu định đưa vào paper: chạy thêm seed (`NAME=2_lstm_s1 ... train.seed=1`) cho cả bước 1 và 2 rồi báo trung bình và độ lệch.

## 6. Đọc kết quả

Mỗi lần chạy có `logs/epoch_metrics.csv`, `logs/training.log`, `checkpoints/best.pth`, `predictions/`, `reports/val_metrics.json`.

| Cột | Ý nghĩa |
|---|---|
| `val_auc_movad` | **chỉ số chính**, cùng giao thức với MOVAD, dùng để chọn checkpoint |
| `val_pm_auc` | chỉ so các frame có cùng số thứ tự; đếm frame được đúng 0,5 |
| `val_auc_all`, `val_auc_t15` | mọi frame; frame `t ≥ 15` như Simple-TAD |
| `val_auc_movad_ego`, `_nonego` | xe quay phim có / không liên quan trực tiếp |
| `val_ap_movad`, `val_loss` | average precision; cross-entropy cân bằng hai lớp, trên các frame của `auc_movad` |
| `train_auc` | đo trong lúc train, có augment |

- **Train cao, val đứng yên:** overfit. Tăng `model.drop_path` (0,2) hoặc `model.dropout`.
- **Cả hai đều thấp:** underfit. Train lâu hơn hoặc chỉnh `train.lr`.
- **`auc_movad` tăng mà `pm_auc` không tăng khi thêm LSTM:** LSTM có thể đang đếm frame. Trên DoTA, chỉ riêng số thứ tự frame đã cho AUC khoảng 0,77 (đo trước đây, trên mọi frame).

## 7. Giới hạn

1. **Chưa bảo đảm đạt 82.** Chưa có số đo nào cho backbone lai này. Trước đây ViT-S from scratch chỉ được 0,606 val, và 0,774 sau khi tự pretrain MAE trên DoTA.
2. Chỉ giữ **một phần** Swin. Gọi là "biến thể của MOVAD train from scratch", không gọi là "tái lập MOVAD".
3. Ảnh bị ép về hình vuông; MOVAD giữ tỉ lệ 4:3 và thêm viền. Độ phân giải cũng khác.
4. Epoch, learning rate, batch là giá trị khởi đầu, chưa chỉnh. Code chạy trên **một GPU**; có hai GPU thì chạy hai config song song bằng `CUDA_VISIBLE_DEVICES`.
5. Trong repo MOVAD chỉ có hai tập, train và val chính thức (chính là tập test ở đây), nên checkpoint của họ có vẻ được chọn trên tập test. Bản này chọn trên 328 video tách từ train.
6. `train.init` chỉ nhận checkpoint do chính thư mục này tạo ra, để giữ ràng buộc from scratch.

## 8. Test đã có

Kích thước đầu ra; không nhìn tương lai (gradient từ frame sau bằng 0); chạy từng frame cho kết quả trùng chạy cả video; mặt nạ của shifted window;
mỗi frame train xuất hiện đúng một lần mỗi epoch và đúng nhãn; trọng số lớp; loss; gradient checkpointing; chạy trọn các bước 1, 2, 3, resume và chấm điểm trên 10 video DoTA thật với model thu nhỏ.
Ngoài ra, model đúng cỡ (bản lai và bản toàn conv, chưa LSTM) học thuộc được 32 frame thật sau 40 bước trên CPU. Điều này chỉ chứng tỏ code học được, không nói gì về AUC.
