# Phân tích PromptTAD (2026-12-15)

Nguồn: repo `Smartpearkorl/PromptTAD`, commit 0ee73b2 (code + readme). **Chưa đọc toàn văn paper** (IEEE chặn). Chỉ đọc code, không chạy.

## 1. Trả lời câu hỏi chính
**Có. PromptTAD dùng bbox GT của DoTA để giám sát khi train.** Bbox YOLOv9 được ghép Hungarian với bbox GT; vật ghép được mang nhãn 1, còn lại nhãn 0, rồi tính cross-entropy (`runner/train.py`, `models/componets.py:10`). Vì vậy ý "dùng bbox DoTA làm giám sát phụ" **không còn mới**.

## 2. Thiết kế
| Mục | PromptTAD |
|---|---|
| Backbone | Video Swin-B, pretrained Something-Something v2, 4 khung `[t-3..t]` |
| Trí nhớ | LSTM 3 tầng, nhân quả (kiểu MOVAD) |
| Độ phân giải | 640×480, giữ tỉ lệ và thêm viền |
| Bbox lúc test | **Cần YOLOv9** (pretrained); GT không đi vào mô hình |
| Chấm | Online, AUC gốc; bản có median filter + min-max theo video được in riêng, không phải mặc định |
| Khung được chấm | 3 … T−2, nhãn `start ≤ t < end` |

## 3. Kết quả họ công bố (readme)
"Subset" là các video test có vật thể bất thường nhỏ (`selet_mini_box`, `runner/src/custom_tools.py:1322`): có ít nhất một bbox GT nhỏ hơn ngưỡng. Code có các ngưỡng 2667, 5000 và tên "10K"; **không rõ bản công bố dùng ngưỡng nào**.

| FPN | Prompt | Loss vật thể | AUC test | AUC subset |
|---|---|---|---|---|
| – | – | – | 81,62 | 75,80 |
| – | có | – | 82,69 | 76,50 |
| có | có | – | 83,04 | 77,04 |
| có | có | có | **83,87** | **78,77** |

Loss vật thể thêm 0,83 điểm toàn bộ và 1,73 điểm trên vật nhỏ. Sau mọi cải tiến, vật nhỏ vẫn thấp hơn toàn bộ 5,1 điểm (trước đó 5,8).

Ego / non-ego (Bảng 7 của Simple-TAD, trung bình 9 loại do tôi tính): MOVAD 83,1 / 76,8; PromptTAD 85,7 / 81,3; DAPT-L 88,1 / 83,7. Khoảng cách: 6,3 → 4,4 → 4,4.

**Sửa số cũ:** cột AVG in trong Simple-TAD cho DAPT-L (90,7 / 85,2) không bằng trung bình 9 loại cùng hàng. Vì vậy mức hụt "5,5" là theo cột AVG, còn theo trung bình 9 loại là 4,4.

## 4. Điểm yếu thấy trong code
1. **Lật ảnh làm sai nhãn vật thể.** Khi train, ảnh và bbox YOLO được lật ngang nhưng bbox GT thì không (`dota.py`, `Dota.__getitem__`), sau đó mới ghép hai bên. Khoảng một nửa số khung bị ghép với vị trí đối xứng.
2. **Lật độc lập từng khung** (`RandomHorizontalFlip` tung đồng xu theo T), nên chuyển động trong clip bị xáo trộn.
3. **Ghép không có ngưỡng IoU.** Nếu YOLO bỏ sót vật gây tai nạn, một vật khác vẫn bị gán nhãn 1. Vật nhỏ dễ bị bỏ sót nhất.
4. **21,9% khung tai nạn của DoTA không có bbox GT** (34.281 / 156.728; tôi đếm trên cả train và test). Ở các khung này mọi vật đều bị gán nhãn 0.
5. `metadata_val` (tập test) được chấm mỗi 20 epoch, không có tập val riêng; bản phát hành là epoch 120 / 200. Cách chọn epoch không được nêu trong repo, nên **không kết luận** là họ chọn theo test.

Chưa đo được ảnh hưởng của các điểm này lên AUC.

## 5. So với mô hình của mình trên cùng khung và cùng quy ước nhãn
| Mô hình | AUC test | Pretrained | Detector lúc test |
|---|---|---|---|
| PromptTAD, không prompt | 81,62 | có | không |
| Baseline R(2+1)D from scratch, 1 góc | **83,08** | **không** | không |
| PromptTAD đầy đủ | 83,87 | có | có |
| Encoder from scratch, 10-crop | **84,27** | **không** | không |

Lưu ý: 10-crop dùng 10 lần suy luận nên không ngang hàng với PromptTAD; baseline 1 góc mới là phép so công bằng. Mỗi bên chạy một lần. Tôi dùng đủ 1.402 video; PromptTAD có bước loại video lỗi số khung nên có thể lệch vài video.

Tập vật nhỏ tự dựng lại:

| Ngưỡng (px) | Số video | % non-ego | Encoder 10-crop | Baseline |
|---|---|---|---|---|
| 2.667 | 334 | 76,3 | 79,37 | 78,15 |
| 5.000 | 511 | 71,4 | 80,18 | 78,95 |
| 10.000 | 737 | 64,6 | 81,50 | 80,30 |

Không so được với 78,77 của họ khi chưa có file `minibox_val_split.txt`. Vật nhỏ và non-ego trùng nhau nhiều: cần tách riêng hai yếu tố.

## 6. Phát hiện cho C1: khung bắt đầu chấm làm AUC đổi 2 điểm
Cùng mô hình, cùng dự đoán:

| Chấm từ khung | Encoder | Baseline | Ai dùng |
|---|---|---|---|
| 0 | 84,93 | 83,79 | |
| 3 | 84,27 | 83,08 | PromptTAD |
| 7 | 83,41 | 82,06 | |
| 15 | 82,97 | 81,67 | Simple-TAD |

Các khung đầu video hầu như đều bình thường và dễ. Bảng so sánh của Simple-TAD đặt PromptTAD (chấm từ khung 3) cạnh mô hình chấm từ khung 15. Với mô hình của mình, 7 khung đầu còn có đầu vào phải đệm, nên có thể là một dấu hiệu nhận biết "đầu video"; mốc 7 trở đi an toàn hơn.

## 7. Hệ quả cho C3
**Đã có người làm:** prompt vật thể, giám sát bằng bbox DoTA, nhắm vật nhỏ, đo AUC trên tập vật nhỏ.

**Còn trống:**
- Không cần detector lúc test.
- Giám sát vị trí trực tiếp trên feature map bằng bbox GT, không qua detector nên không mất vật YOLO bỏ sót.
- Làm từ đầu, không pretrained.
- Tách riêng ảnh hưởng của kích thước và ego/non-ego.

Các điểm này là cải tiến từng phần, chưa đủ mạnh để làm đóng góp chính. Đề xuất: hạ C3 thành một thành phần hỗ trợ C2/C4, và phải so với một bản loss vật thể kiểu PromptTAD.
