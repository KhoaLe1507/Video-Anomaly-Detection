# Dựng lại dữ liệu: DoTA, DADA-2000, CAP-DATA

Ghi ngày 2026-12-25, trước khi xóa tạm `data/` để lấy chỗ. Làm theo file này sẽ có lại đúng các cache 128 px đã dùng để train và chấm.
Mọi lệnh chạy ở thư mục gốc của repo.

## 1. Có những gì

| Bộ | Thư mục | Nội dung | Dung lượng | Dùng để |
|---|---|---|---|---|
| DoTA | `data/DoTA/cache_128` | 4.677 video, 477.655 frame, 10 FPS | 22 GB | train / val / test |
| DADA-2000 | `data/DADA2000/cache_128` | **chỉ 1.023 clip test**, 276.821 frame, 30 FPS | 13 GB | chấm zero-shot, và lọc trùng CAP |
| CAP-DATA | `data/CAP/frames_128` | 3.910 clip đã tải, **3.033 clip được dùng** | 22 GB | train thêm (`oneshot/configs/dota_cap.yaml`) |

Mỗi video là một file `.npy` uint8 `[T,128,128,3]`: cả khung hình ép về 128x128 (bicubic), giữ đủ mọi frame gốc.

Nguồn và phiên bản:

| Thứ | Nguồn | Phiên bản |
|---|---|---|
| Frame DoTA | Kaggle `uom200399g/dota-dataset` (bản đăng lại của bên thứ ba; link Drive chính thức đã chết) | zip 58.958.710.595 byte, cập nhật 2024-12-19 |
| Annotation và split DoTA | GitHub `MoonBlvd/Detection-of-Traffic-Anomaly`, thư mục `dataset/` | commit `f8f603b8c06a946bc314752947ed480a4f33f82a` |
| Frame DADA và CAP | Hugging Face `JeffreyChou/MM-AU` (CC-BY-NC-4.0) | `540cb1277cb70e91a7022abe852decb3ee9adb0a`, đã ghi cứng trong code |
| Annotation và split DADA | Hugging Face `tue-mps/simple-tad`, `datasets/D2K.zip` | `a119df6fd334c8bdfd18ae6bed31e4b4b60cac74` |
| Annotation CAP | GitHub `jeffreychou777/LOTVS-MM-AU`, `video_metadata.json` | commit `2b205a48d81f78b0c09d387d04a333aca9fc5949` |

Split 2.947 train / 328 val / 1.402 test của DoTA nằm trong git: `outputs/time_vad_scratch/splits/`.

## 2. Thư mục `data_manifest/`

| File | Nội dung |
|---|---|
| `dota.sha256.gz`, `dada.sha256.gz`, `cap.sha256.gz` | mã băm của từng clip, để biết bản dựng lại có y hệt không |
| `cap_clips.csv` | từng clip CAP: được dùng hay bị loại, lý do, clip DoTA/DADA giống nhất và điểm giống |
| `cap_matches.json.gz`, `cap_sequences.json.gz` | kết quả so trùng (bước cần GPU) |
| `cap_index.json.gz` | danh sách 3.033 clip và nhãn từng frame mà code train đọc |

## 3. Xóa cho đúng

**Không xóa cả thư mục `data/`.** Chỉ xóa frame và các file đánh dấu "đã xong"; annotation và file nhỏ (khoảng 30 MB) nên giữ lại.
Nếu để sót file đánh dấu, script sẽ tưởng đã có dữ liệu và bỏ qua việc tải lại.

```bash
rm -r data/DoTA/cache_128 data/DADA2000/cache_128 data/CAP/frames_128
rm -f data/CAP/done_* data/DoTA/raw/dota-dataset.zip.done data/DoTA/raw/dota-dataset.zip.crc_ok
```

## 4. Dựng lại

Chuẩn bị: Python 3.12, `pip install -r requirements.txt` (giữ `pillow==12.3.0`, vì bản khác có thể giải mã JPEG lệch vài giá trị pixel),
token Kaggle trong `~/.kaggle/` (chỉ DoTA cần), và các lệnh `curl`, `gzip`, `unzip`.
Ba bộ độc lập với nhau, chỉ cần dựng bộ nào thì làm bộ đó. Mạng ngắt thì chạy lại đúng lệnh cũ.

### 4.1 DoTA: cần khoảng 86 GB trống lúc cao nhất, còn lại 22 GB
Lần trước: tải 50 phút, kiểm tra 1,5 phút, tạo cache khoảng 2 phút.

```bash
# annotation (bỏ qua nếu data/DoTA/dataset vẫn còn)
git clone https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly /tmp/dota_repo
git -C /tmp/dota_repo checkout f8f603b8c06a946bc314752947ed480a4f33f82a
mkdir -p data/DoTA/dataset && cp -r /tmp/dota_repo/dataset/. data/DoTA/dataset/
(cd data/DoTA/dataset && unzip -n DoTA_annotations.zip)

# frame: tải zip, kiểm tra CRC, tạo cache thẳng từ zip (không giải nén)
python tools/download_dota.py --root data/DoTA --stage download
python tools/download_dota.py --root data/DoTA --stage verify
python tools/build_cache.py --zip data/DoTA/raw/dota-dataset.zip --out data/DoTA/cache_128 --size 128 --workers 30
python tools/data_manifest.py check dota
rm data/DoTA/raw/dota-dataset.zip*          # chỉ khi dòng trên báo DATA OK
```
Muốn làm bản 224 px thì giữ lại file zip và chạy `build_cache.py` với `--size 256 --out data/DoTA/cache_256`.

### 4.2 DADA-2000: cần khoảng 25 GB trống, còn lại 13 GB
Lần trước: 38 phút. Script đọc cuốn chiếu 124 GB và xóa từng phần ngay sau khi đọc. Không cần token.

```bash
# annotation (bỏ qua nếu data/DADA2000/raw_anno vẫn còn)
mkdir -p data/DADA2000/raw_anno
curl -fL -o data/DADA2000/raw_anno/D2K.zip https://huggingface.co/tue-mps/simple-tad/resolve/a119df6fd334c8bdfd18ae6bed31e4b4b60cac74/datasets/D2K.zip
unzip -oq data/DADA2000/raw_anno/D2K.zip -d data/DADA2000/raw_anno

python tools/build_dada_cache.py --root data/DADA2000 --workers 8 --no-jpeg --test-only
python tools/data_manifest.py check dada
```
**Phải có `--test-only`.** Thiếu nó sẽ tạo thêm 939 clip train, khác bản hiện tại, và làm sai phép so trùng ở mục 5.

### 4.3 CAP-DATA: cần khoảng 55 GB trống nếu chạy cả 5 nhóm cùng lúc, còn lại 22 GB
Lần trước: mỗi nhóm 20-65 phút. Script đọc cuốn chiếu 267 GB. Không cần token. Ít chỗ thì chạy từng nhóm một.

```bash
# annotation (bỏ qua nếu data/CAP/metadata.json vẫn còn)
mkdir -p data/CAP/logs
curl -fL -o data/CAP/metadata.json https://raw.githubusercontent.com/jeffreychou777/LOTVS-MM-AU/2b205a48d81f78b0c09d387d04a333aca9fc5949/video_metadata.json

for g in 1-10 11 12-42 43 44-62; do
  python tools/build_cap_cache.py stream --out data/CAP --group $g > data/CAP/logs/$g.log 2>&1 &
done; wait
tail -qn 1 data/CAP/logs/*.log              # cả 5 dòng phải có chữ "complete"

python tools/data_manifest.py restore-cap   # lấy lại kết quả lọc trùng đã lưu, không cần GPU
python tools/data_manifest.py check cap
```

### 4.4 Kiểm tra cuối
```bash
python tools/data_manifest.py check         # cả ba bộ, khoảng nửa phút; phải in DATA OK
```
Nếu báo `different`: xem lại phiên bản Pillow trước, rồi đến nguồn tải.

## 5. CAP được lọc trùng thế nào

CAP-DATA chứa rất nhiều video của DoTA, nên train thẳng sẽ lộ val/test. Code: `tools/build_cap_cache.py`.

1. **Bỏ theo số ID ngay lúc tải.** Chỉ giữ ID 6000-8999 và từ 12000 trở lên. Mẫu thử 826 clip cho thấy các ID còn lại gần như toàn là bản sao DoTA.
2. **`match`: so 16 frame** rải đều của mỗi clip với mọi frame của toàn bộ DoTA (train, val, test) và của DADA test (lấy 1/3 số frame).
   Đặc trưng là ảnh xám 16x16 đã lọc thông cao và chuẩn hóa tương phản, so cả bản lật gương và 5 kiểu cắt viền.
3. **`sequences`: so từng đoạn 1 giây** (5 frame cách nhau 0,2 giây), để bắt bản sao chỉ trùng một phần, bị cắt hoặc dán watermark khác.
4. **`index`: loại clip** nếu vượt bất kỳ ngưỡng nào với DoTA hoặc DADA test: `sequences` > 0,64; trung bình 16 frame > 0,66; frame giống thứ nhì > 0,76.
   Ngưỡng đặt bằng cách xem tận mắt các cặp: bản sao thấp nhất từng thấy là 0,67, còn 75 cặp ngay dưới 0,64 không có bản sao nào.

| Kết quả | Số clip |
|---|---|
| Đã tải | 3.910 |
| Loại vì trùng DoTA | 710 |
| Loại vì trùng DADA test | 33 |
| Loại vì không rõ FPS (ID 6000-6499 và 12000-12999) | 102 |
| Loại vì không có frame tai nạn sau 1,5 giây đầu | 31 |
| Loại vì số frame không khớp annotation | 1 |
| **Được dùng** | **3.033** (1.832 clip 30 FPS, 1.201 clip 10 FPS) |

Nhãn CAP: frame từ `t_ai` đến 0,5 giây trước va chạm, và từ 0,5 giây trước đến 1 giây sau khi kết thúc, được gán -1 (không tính loss), vì CAP đánh dấu sớm hơn DoTA khoảng 1 giây.

Việc lọc này chỉ dành cho CAP. Trùng lặp giữa DADA và DoTA **chưa kiểm tra**.

Muốn chạy lại phép lọc từ đầu thay vì dùng kết quả đã lưu (cần GPU, và cần cache DoTA cùng DADA test):
```bash
CUDA_VISIBLE_DEVICES=0 python tools/build_cap_cache.py match --out data/CAP
CUDA_VISIBLE_DEVICES=0 python tools/build_cap_cache.py sequences --out data/CAP
python tools/build_cap_cache.py index --out data/CAP
```
Điểm giống có thể lệch ở chữ số cuối nếu đổi GPU hoặc bản Torch; khi đó `check cap` có thể báo khác ở `matches.json` và `sequences.json`.

## 6. Đã kiểm chứng đến đâu
Ngày 2026-12-25, tải lại một mẩu nhỏ từ đúng các nguồn trên rồi so với cache đang có:

| Bộ | Đã thử | Kết quả |
|---|---|---|
| DoTA | 24 frame của 12 video, tải lẻ từ Kaggle | 24/24 giống từng pixel |
| DADA-2000 | 11 clip test ở đầu kho nén | 11/11 giống từng byte |
| CAP-DATA | 17 clip ở đầu nhóm `44-62` | 17/17 giống từng pixel |
| Annotation cả ba bộ | tải lại, so mã băm | giống |
| `index.json` của CAP | tạo lại từ `matches` và `sequences` đã lưu | giống từng byte |

**Chưa thử:** tải lại trọn vẹn cả ba bộ, và chạy lại `match` / `sequences` trên GPU.
Rủi ro còn lại: nguồn bị gỡ, nhất là bản DoTA trên Kaggle. Khi đó mã băm chỉ giúp nhận ra dữ liệu đúng chứ không khôi phục được dữ liệu.
Muốn chắc chắn thì chép `data/DoTA/cache_128` (22 GB) sang ổ khác hoặc Google Drive trước khi xóa.

## 7. Bản 256 px (để train ở 224)
Ghi ngày 2026-12-30. Tỉ lệ giữ như bản cũ: 128 → 112 thành 256 → 224. Phép lọc trùng vẫn dùng kết quả ở 128 px; bản 256 chỉ lấy đúng 3.033 clip CAP đã chọn.

| Bộ | Lệnh | Kết quả |
|---|---|---|
| DoTA | `python tools/build_jpeg_cache.py --out data/DoTA/cache_256 --size 256` (cần file zip ở mục 4.1) | `data/DoTA/cache_256/*.jpgs` |
| CAP | `python tools/data_manifest.py restore-cap`, rồi `build_cap_cache.py stream --out data/CAP --group <nhóm> --size 256` cho cả 5 nhóm ở mục 4.3 | `data/CAP/frames_256/*.jpgs` |
| DADA test | `python tools/build_dada_cache.py --root data/DADA2000 --workers 8 --no-jpeg --test-only --size 256` | `data/DADA2000/cache_256/*.jpgs` |

- `.jpgs` là JPEG q95 cho từng video (`src/jpeg_cache.py`), nhỏ hơn `.npy` nhiều lần. Code đọc được cả hai loại.
- Trên server: `./oneshot/run_224.sh cache` làm cả DoTA và CAP. DADA chỉ cần khi chấm zero-shot.
- Trên Colab: `cache_256` của DoTA (4 file tar) nằm ở Drive `VAD/data/`; `colab/setup_data224.sh` kiểm tra chúng rồi tạo thêm 5 file `cap_256.<nhóm>.tar` và `dada_256.tar` (máy CPU).
- Kiểm tra: `python tools/check_cache.py data/DoTA/cache_256` và `python tools/build_cap_cache.py check --out data/CAP --size 256`. `data_manifest.py check` chỉ dùng cho bản 128.
