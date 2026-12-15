# Dữ liệu thêm cho C4 (2026-12-15)
Quyết định của người dùng: khởi tạo ngẫu nhiên, được thêm video lái xe khác, không dùng trọng số có sẵn.

## DoTA: nguồn chung giữa train và test (`tools/source_overlap.py`)
- 1.399/1.402 clip test lấy từ video YouTube cũng có trong train; 815 clip test cách một clip train không quá 10 khung trong video nguồn. Không clip nào chồng thời gian.
- Xem mắt 16 cặp liền kề chọn ngẫu nhiên và 8 cặp giống nhau nhất (tương quan ảnh 16×16, cao nhất 0,977): đều là vụ khác nhau. Chưa thấy bằng chứng lặp cảnh, nhưng phép dò thô nên không loại trừ được.
- Ý nghĩa cho C1: tập chia theo clip, không theo nguồn; train và test dùng chung kênh, logo và kiểu biên tập.

## Ứng viên
| Bộ | Số video | Nhãn thời gian | Tải | Vấn đề |
|---|---|---|---|---|
| CAP-DATA (MM-AU) | 9.768 có nhãn (file của Simple-TAD) | bắt đầu, kết thúc, va chạm, tổng số khung | Hugging Face `JeffreyChou/MM-AU`, không khóa, 267 GB nén, CC-BY-NC-4.0 | **Chứa DoTA, CCD, A3D, DADA-2000** (arXiv 2212.09381, mục III) |
| DADA-2000 | 2.000 | cửa sổ tai nạn | cùng kho (131 GB) hoặc Baidu | Định nghĩa bắt đầu khác: vật tai nạn xuất hiện nửa thân |
| Nexar | 1.500 (750 dương) | thời điểm va chạm và cảnh báo, không có kết thúc | Hugging Face, phải chấp nhận điều khoản, 31,4 GB | Không có nhãn kết thúc, chỉ ego |
| CCD | 1.500 tai nạn + 3.000 thường | nhãn từng khung, 50 khung | Google Drive | Đã nằm trong CAP-DATA; có YouTube ID |
| BDD100K | 100.000, bình thường | không | khoảng 1,8 TB | Quá lớn; chỉ dùng cho tự giám sát |

Chọn: **CAP-DATA sau khi lọc trùng**. DoTA có 4.677 clip, nên nếu tất cả đều nằm trong đó thì vẫn còn khoảng 5.100 video mới.

## Cảnh báo rò rỉ
- Simple-TAD pretrain các bản DAPT bằng BDD100K + CAP-DATA. Họ có thể đã cho mô hình xem ảnh (không nhãn) của DoTA test. Chưa kiểm chứng họ đã lọc hay chưa; không được khẳng định trong bài nếu chưa đối chiếu ảnh.
- Không lọc được bằng metadata: số cặp khớp (độ dài, bắt đầu, kết thúc) không cao hơn rõ mức ngẫu nhiên. Phải lọc bằng ảnh.

## Quy trình
1. Tải từng phần, giải nén nối tiếp, thu nhỏ rồi xóa bản gốc (ổ D còn 100 GB, không chứa đủ bản nén).
2. Dò trùng bằng dấu vân tay ảnh trên mọi khung với toàn bộ DoTA. Kiểm chứng bộ dò: DoTA train phải được tìm thấy trong CAP-DATA.
3. Bỏ mọi video khớp DoTA val hoặc test; bỏ khớp DoTA train để không đếm đôi.
4. Kiểm tra fps: nhãn và tốc độ phải quy về 10 FPS.
5. Ba nhánh train cùng mã: chỉ DoTA; DoTA + CAP (train chung rồi tinh chỉnh trên DoTA); pretrained để đối chứng nếu được duyệt.
