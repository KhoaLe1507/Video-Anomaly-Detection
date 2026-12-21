# Literature review cho C1–C4 (2026-12-15)

**Cách chọn.** Chỉ giữ các công trình làm trực tiếp trên DoTA hoặc giải đúng câu hỏi của một đóng góp, ưu tiên 2024–2026. PKD (2020) được giữ vì là bài gốc của kỹ thuật C2 định dùng.

**Mức độ đọc.**
- **[Đ]** đã đọc toàn văn hoặc code.
- **[P]** đọc nguyên văn một phần, phần còn lại qua bản tóm tắt tự động.
- **[X]** không mở được toàn văn.

"Chưa thấy" nghĩa là không thấy trong các bài liệt kê ở đây, không phải khẳng định chưa ai làm.

## Tóm tắt

| | Đã giải quyết đến đâu | Phần còn trống | Rủi ro trùng |
|---|---|---|---|
| C1 | Đã có 2 bài năm 2026 tách AUC thành cặp trong cùng video và khác video, trên video giám sát | Video lái xe/DoTA; nhìn tương lai; chuẩn hóa theo video; lỗi nhãn của code chấm; tách lỗi theo ranh giới | Trung bình |
| C2 | Chưng cất offline → online đã có từ 2020. Trí nhớ nhân quả trên DoTA đã có (MOVAD) | Khoảng cách online–offline trên DoTA; pha sau tai nạn và mốc kết thúc | Trung bình–cao |
| C3 | PromptTAD đã giám sát bằng bbox DoTA, nhắm vật nhỏ và đo trên tập vật nhỏ | Không cần detector lúc test; from scratch; tách kích thước khỏi ego/non-ego | **Cao, đã xác nhận từ code** |
| C4 | Simple-TAD so nhiều kiểu pretrain, không có thí nghiệm from scratch | Đối chứng from scratch và pretrained trên DoTA | Thấp |

## C1 — Phân tích lỗi và kiểm tra giao thức

| Công trình | Đã làm | Chưa làm |
|---|---|---|
| Abdulaziz & Bondarev, *Auditing Frame-Level AUC in Weakly Supervised VAD*, arXiv 2608.11985 (2026) [P] | UCF-Crime. Tách AUC theo toàn cục, từng loại, trong từng video; bootstrap theo cặp video; thiên lệch cảnh | Không có video lái xe; chưa thấy nhân quả, chuẩn hóa, lỗi code, tách theo ranh giới |
| Song & Lee, *Look Inside Each Video*, arXiv 2608.21854 (2026) [P] | Công thức Micro = w·Within + (1−w)·Cross. Cặp trong cùng video chỉ chiếm 0,071–0,388%. Khảo sát 113 bài VAD | Phụ lục H đo tIoU, không tách lỗi theo vị trí quanh ranh giới; chưa thấy DoTA hay online/offline |
| Rashvand et al., *From Frames to Events*, arXiv 2604.09327 (2026) [P] | Đánh giá theo sự kiện (tIoU, F1) trên VAD dựa vào tư thế người | Không có video lái xe |
| Goldshmidt et al., *BADAS*, arXiv 2510.14876 (2025) [Đ] | Gán lại nhãn DoTA; 43,8% là non-ego; nêu mốc "inevitable" của DoTA là chủ quan | Không kiểm tra giao thức AUC |
| Orlova et al., *Simple-TAD*, arXiv 2507.09338, ICCVW 2025 [Đ] | Sửa nhãn khoảng 1% clip DoTA (sai mốc thời gian, ghép nhầm clip) | Không phân tích theo thời gian |

**Hệ quả.** Việc tách cặp trong/khác video **không còn mới**, phải trích dẫn hai bài đầu. Số của ta trên DoTA (0,067% cặp trong cùng video) khớp với quan sát của họ. Phần riêng của C1 là bốn mục ở cột "còn trống".

## C2 — Online đuổi kịp offline, sửa ranh giới

| Công trình | Đã làm | Chưa làm |
|---|---|---|
| Zhao et al., *Privileged Knowledge Distillation for Online Action Detection*, arXiv 2011.09158 (2020) [P] | Thầy thấy tương lai dạy trò nhân quả. TVSeries 85,40 → 86,44 (thầy 87,94), lấy lại 41%. THUMOS14 61,65 → 64,45 (thầy 66,91), lấy lại 53% | Không có video lái xe; đặc trưng pretrained Kinetics |
| Reza et al., *OnPoint*, arXiv 2607.00289 (2026) [P] | Chưng cất nhiều mức offline → online, 5 bộ dữ liệu hành động; mức lấy lại khoảng 10–39% (số từ bản tóm tắt, cần kiểm tra lại) | Không có video lái xe |
| Rossi et al., *MOVAD*, ICASSP 2024 [Đ: code] | Nhân quả trên DoTA, Video Swin + LSTM nhớ dài; 74,46 → 79,21 khi thêm trí nhớ dài; tốt nhất 82,17 | Không so với bản offline; không có pha; dùng pretrained |
| Zou et al., *RiskProp*, arXiv 2603.27165 (2026) [P] | Dự đoán sớm tai nạn. Chỉ tin nhãn khung va chạm, lan truyền rủi ro bằng dự đoán của khung kế tiếp | Dừng ở lúc va chạm; không chấm DoTA riêng |
| Zhao et al., *Temporal Occurrence Prediction*, arXiv 2510.22260 (2025) [P] | Dự đoán điểm tai nạn ở 20 mốc tương lai (0,1–2,0 giây) thay cho nhãn 0/1 | Chấm trên CAP và DADA; không có pha sau tai nạn |

**Hệ quả.**
- Chưng cất, trí nhớ dài, nhãn mềm và dự đoán thời gian đến tai nạn **đều đã có**. Không nhận riêng từng thứ là mới.
- Nhóm dự đoán sớm **dừng lại ở va chạm**. Chưa bài nào ở đây học hoặc đánh giá **mốc kết thúc**, trong khi 31% cặp sai của ta nằm trong 2 giây sau mốc đó.
- Chưa bài nào ở đây đo khoảng cách online–offline trên DoTA với cùng một mô hình.
- Mức lấy lại 41–53% của PKD là mốc tham chiếu thực tế. "Online ngang offline" là mục tiêu quá cao; "thu hẹp khoảng cách" thì hợp lý.

## C3 — Vật thể nhỏ và non-ego

| Công trình | Đã làm | Chưa làm |
|---|---|---|
| Qiu et al., *PromptTAD*, IEEE RA-L 10(7), 2025, DOI 10.1109/lra.2025.3572428 [Đ: code + readme; paper X] | Bbox YOLOv9 làm prompt, **loss vật thể giám sát bằng bbox DoTA**. DoTA 83,87; tập vật nhỏ 78,77 (từ 75,80) | Cần YOLOv9 lúc test và Video Swin pretrained. Chi tiết: `prompttad_analysis.md` |
| Orlova et al., *Simple-TAD* [Đ] | AUC trung bình theo loại trên DoTA, ego / non-ego: S 89,9 / 81,6; B 90,7 / 84,1; L 90,7 / 85,2 | Chỉ báo cáo, không giải quyết; không đo theo kích thước |
| Hu et al., *Deep Spatio-Temporal Memory and Interaction Network*, Sensors 26(15):4979 (2026) [Đ] | 640×480, DoTA 80,9. Non-ego thấp hơn ego ở cả 8 loại có một giá trị duy nhất | Chỉ nhắc vật nhỏ, không đo. Trích dẫn trong bài có nhiều chỗ không khớp |
| *BADAS* [Đ] | Coi non-ego là nhiễu và loại khỏi bài toán | Hướng ngược với C3, cần lập luận vì sao non-ego vẫn quan trọng |

**Hệ quả.**
- **Khoảng cách ego/non-ego không phải là vấn đề riêng của train from scratch.** Mô hình pretrained mạnh nhất vẫn hụt 5,5 điểm theo cột AVG (4,4 theo trung bình 9 loại; cột AVG của bài không khớp các loại cùng hàng), bản nhỏ hụt 8,3 điểm theo cột AVG. Của ta là 8,6 (cách tính khác, chỉ để tham khảo).
- **Tăng độ phân giải có thể chưa đủ.** Bài trên Sensors chạy ở 640×480 mà non-ego vẫn thấp hơn. Vì vậy nên làm thí nghiệm phóng to vùng bbox trước khi train.

## C4 — Có cần pretrained không?

| Công trình | Đã làm | Chưa làm |
|---|---|---|
| Orlova et al., *Simple-TAD* [Đ] | So tự giám sát, giám sát yếu, giám sát đầy đủ và thích nghi miền. Kết luận: pretrain tự giám sát tốt nhất, video lái xe bình thường là đủ | **Không có thí nghiệm nào khởi tạo ngẫu nhiên** |
| Köpüklü et al., *Driver Anomaly Detection*, WACV 2021 [Đ: phần liên quan] | Camera trong xe, ResNet-18: scratch 0,9655, pretrain Kinetics-600 0,9620 | Bài toán khác, dữ liệu khác |

**Dấu hiệu ban đầu.** R(2+1)D của Simple-TAD đại diện cho nhóm pretrain có giám sát, đạt 81,5 (16 khung, 224×224). R(2+1)D from scratch của ta đạt 81,8 (8 khung, 112×112), cùng tập khung t ≥ 15. Đây chưa phải bằng chứng: hai bên khác đầu vào, mỗi bên chỉ chạy một lần, và bài không nêu rõ checkpoint pretrained nào.

**Hệ quả.** Câu hỏi nên đặt theo kiến trúc. Với CNN 3D, pretrain có giám sát có thể không giúp nhiều. Với ViT pretrain tự giám sát thì lợi thế vẫn lớn (86,4–88,4).

## Cần bổ sung trước khi viết bài

1. **Toàn văn PromptTAD** (IEEE chặn truy cập tự động). Code đã đọc, rủi ro trùng với C3 đã xác nhận.
2. **ISCRTAD** (Liang et al., IEEE T-ITS 2025, *An interaction-scene collaborative representation framework for detecting traffic anomalies in driving videos*; 86,2 theo Simple-TAD) và **MASC** (Pattern Recognition 2026): chưa đọc được.
3. Kiểm tra lại trên PDF các số lấy từ bản tóm tắt, nhất là OnPoint.
4. Tìm thêm về phân đoạn pha tai nạn trước khi nhận "pha sau tai nạn" là mới.
