# Proposed method v2 (2026-12-15) — thiết kế, chưa train

> Bản chốt để chạy: `proposed_method_final.md`.

Thay phần C2/C3 cũ trong `research_plan.md`. Số thiết kế lấy từ **validation** (328 video), đo bằng `tools/design_diagnostics.py` và `tools/position_prior.py`, không train mạng nào.

## 1. Số đo dẫn tới thiết kế

### 1a. Lối tắt vị trí khung (mới, cho C1)
P(tai nạn | số thứ tự khung), khớp trên nhãn train, không nhìn ảnh:

| | Val AUC | Test AUC | Test, t ≥ 15 | Test, AUC cùng vị trí |
|---|---|---|---|---|
| Chỉ số thứ tự khung | 0,7953 | 0,7702 | 0,7135 | 0,5000 |
| Encoder | 0,8564 | 0,8506 | 0,8317 | 0,8072 |
| Encoder + số thứ tự khung | 0,8911 | 0,8785 | 0,8517 | 0,8072 |

(Nhãn `start ≤ t ≤ end`. Không có tham số nào chỉnh trên val/test.)

- **AUC cùng vị trí (position-matched AUC):** chỉ so khung tai nạn với khung bình thường ở **cùng số thứ tự khung**. Điểm chỉ dựa vào vị trí luôn được đúng 0,5.
- Một module có trí nhớ được train từ khung 0 có thể học cách đếm khung và tăng AUC mà không hiểu video hơn. Cách cắt clip của DoTA tạo ra quy luật này; camera thật không có.
- Chưa có bằng chứng bài nào đã ăn điểm từ lối tắt này. MOVAD và PromptTAD train bằng đoạn 8 khung bắt đầu ngẫu nhiên (PromptTAD: đọc code; MOVAD: config VCL=8), nên khó học đếm khung.
- Tìm kiếm chưa thấy bài nào báo cáo điều này trên DoTA. Thiên lệch vị trí đã được biết trong video moment retrieval (Otani et al., arXiv 2009.00325), phải trích dẫn.

### 1b. Trần của từng hướng (val, dùng nhãn để giả lập sửa lỗi hoàn hảo)

| Nếu sửa hết | AUC | AUC cùng vị trí |
|---|---|---|
| Hiện tại | 0,8564 | 0,8176 |
| Báo sớm trong 2 s trước tai nạn | 0,8823 | 0,8603 |
| Báo kéo dài sau khi kết thúc | 0,8877 | 0,8608 |
| Cả hai | 0,9147 | 0,9051 |
| Non-ego ngang ego | 0,8999 | 0,8718 |

**Sửa nhận định cũ:** "trần F2 khoảng 86" chỉ đúng cho *vật nhỏ*. Với *non-ego*, trần khoảng 90, tương đương từng ranh giới. Vì vậy phương pháp phải xử lý non-ego.

### 1c. Ý tưởng đã thử và loại
Bộ lọc pha 3 trạng thái (trước / trong / sau) trên điểm có sẵn: bản nhân quả tốt nhất 0,8534, thấp hơn encoder 0,8564. Trộn với encoder được 0,8687 nhưng AUC cùng vị trí giảm 0,8176 → 0,8121: phần tăng đến từ vị trí. Kết luận: **hậu xử lý điểm số là không đủ; trí nhớ phải làm việc trên đặc trưng.**

### 1d. Bằng chứng về C4 đã có (val, t ≥ 15, 1 góc nhìn)

| From scratch / SSL chỉ trên DoTA | Val AUC |
|---|---|
| ViT-S khởi tạo ngẫu nhiên | 0,606 |
| ViT-S + MAE trên DoTA (tốt nhất) | 0,778 |
| R(2+1)D-18 khởi tạo ngẫu nhiên | 0,831 |

Công thức train khác nhau (probe ViT ngắn hơn), nên chỉ là dấu hiệu: với dữ liệu cỡ DoTA, CNN 3D là lựa chọn đúng khi không pretrain. Encoder cũng overfit: train AUC 0,945 trong khi val 0,823 ở epoch cuối, đỉnh ở epoch 5.

## 2. Giả thuyết
- **H1.** Bắt đầu và kết thúc là *thay đổi so với quá khứ gần của chính video*. Mô hình 0,8 s không có gì để so. Cho nó mốc so sánh sẽ giảm lỗi ranh giới.
- **H2.** Non-ego thua vì thay đổi chỉ ở một vùng nhỏ và bị average pooling toàn khung làm loãng. Chấm theo vùng sẽ giảm khoảng cách.
- **H3.** Phần tăng phải còn nguyên trên AUC cùng vị trí.

## 3. Kiến trúc

```
video ─► [A] R(2+1)D-18 nhân quả, chạy dòng ─► lưới đặc trưng 7×7(×) mỗi khung
                                                   │
                         ┌─────────────────────────┤
                         ▼                         ▼
              [B] mốc so sánh quá khứ       đặc trưng hiện tại z_t
                  m_nhanh (~1 s), m_chậm (~4 s)    │
                         └──► z_t, z_t−m_nhanh, z_t−m_chậm
                                      ▼
                   [C] chấm từng vùng ─► gộp top-k vùng + toàn khung
                                      ▼
                   GRU nhỏ ─► [D] 3 pha: trước | TRONG | sau
                                      ▼
                          điểm khung t = P(TRONG)
```

**[A] Encoder chạy dòng.** Đổi đệm thời gian sang nhân quả, thay stride thời gian bằng dilation để có đầu ra ở mọi khung mà vẫn dùng lại được trọng số from scratch đã có. Một lượt chạy đoạn 48 khung cho 48 khung có nhãn, thay vì 48 cửa sổ chồng nhau. Nhờ đó train được encoder và trí nhớ cùng lúc, tránh lỗi đặc trưng train quá tự tin đã gặp ở head TIME-VAD.

**[B] Mốc so sánh.** Trung bình trượt theo từng ô lưới, gần như không có tham số, để hạn chế overfit. *Chống đếm khung:* train từ khung bắt đầu ngẫu nhiên, reset trí nhớ ngẫu nhiên, chuẩn hóa trung bình trượt theo tổng trọng số.

**[C] Chấm theo vùng.** Mỗi ô một điểm, lấy top-k cộng điểm toàn khung. Khi train có thể thêm loss vị trí từ bbox DoTA; không có bbox hay detector lúc test. Đây là phần C3 rút gọn.

**[D] Ba pha.** "Sau tai nạn" là một lớp riêng, để cảnh xe đã dừng hoặc hỏng không bị ép chung với "bình thường".

## 4. Hàm loss
1. Cross-entropy 3 pha trên mọi khung.
2. **Xếp hạng cặp khó:** (a) khung tai nạn với khung trong 2 s ngoài ranh giới của cùng video; (b) khung tai nạn với khung bình thường *cùng số thứ tự khung* của video khác. Cặp (b) không cho lợi từ vị trí.
3. **Thầy offline dạy trò online:** thầy cùng kiến trúc nhưng đọc hai chiều, trò học phân phối pha của thầy. Kỹ thuật có sẵn (PKD 2020), chỉ dùng để đo và thu hẹp khoảng cách, không nhận là mới.

## 5. Thứ tự thí nghiệm và điều kiện dừng
Chỉ số quyết định: AUC cùng vị trí trên val, bootstrap ghép cặp theo video. Giữ một thành phần khi khoảng tin cậy 90% của mức tăng không chứa 0.

| Bước | Thêm gì | Trả lời | Nếu thất bại |
|---|---|---|---|
| 0 | Đo tốc độ, train [A] + pooling thường | Encoder dòng có ngang encoder cũ không | Quay lại cửa sổ 8 khung |
| 1 | [B] | H1 | Bỏ C2 dạng trí nhớ |
| 2 | Bản hai chiều của bước 1 | Khoảng cách online–offline thật | Nếu dưới 1 điểm: bỏ chưng cất |
| 3 | [C] | H2, xem riêng non-ego | Bỏ phần vùng |
| 4 | [D] + loss xếp hạng | Lỗi sau khi kết thúc | Giữ nhãn 2 lớp |
| 5 | Chưng cất | Lấy lại bao nhiêu % khoảng cách | Bỏ |
| 6 | Bản cuối, 3 seed; thêm nhánh pretrained | C4 | – |

Test chỉ được chấm một lần ở bước 6.

## 6. Mục tiêu (chưa phải dự đoán có bằng chứng)
Trần giả lập là 0,9147 khi sửa hết hai ranh giới. Nếu lấy được khoảng một phần ba (tham chiếu: PKD lấy lại 41–53% khoảng cách của họ), val tăng khoảng 2 điểm; cộng một phần ba của non-ego thêm khoảng 1,5 điểm, dù hai phần không cộng dồn trọn vẹn. Mục tiêu test: **AUC 0,87–0,88** (từ 0,8506) và **AUC cùng vị trí 0,83–0,84** (từ 0,8072). Không hứa vượt DAPT-VideoMAE-L (0,884 ở t ≥ 15, pretrained).

## 7. Rủi ro
- Dữ liệu nhỏ: chỉ 2.947 video train. Trí nhớ có thể overfit; vì vậy [B] gần như không tham số.
- Mốc "không thể tránh khỏi" chủ quan, nên phần trước tai nạn khó hơn phần sau.
- Từng thành phần đều có tiền lệ: trí nhớ (MOVAD), chưng cất (PKD), gộp vùng (MIL). Phần mới là cách kết hợp để tránh lối tắt vị trí, pha sau tai nạn, và giao thức đo. Cần tra thêm trước khi nhận là mới, gồm "Strictly Causal Streaming VAD" (arXiv 2608.24810), mới thấy qua kết quả tìm kiếm.

## 8. Đã viết code (2026-12-15) — kiểm thử CPU, chưa train
Code: `src/stream/`, `configs/stream_v2.yaml`, `scripts/stream_ladder.md`, `tools/compare_runs.py`. Test: `python tests/test_stream.py <thư mục tạm>`.

**Hai chỗ thiết kế ở mục 3 sai, đã sửa trong code:**
1. *"Thay stride bằng dilation"* làm encoder nhìn **109 khung** (10,9 s), dài hơn clip trung vị (99 khung). Khi đó encoder tự nó là trí nhớ và không cô lập được tác dụng của [B]. Mặc định mới là `rf9` (9 khung, gần với cửa sổ 8 khung cũ); có sẵn `rf35` và `rf109` để so sánh. Hệ quả: `rf9` train từ đầu, không dùng lại trọng số encoder cũ.
2. *"Khung bắt đầu ngẫu nhiên + reset"* **không đủ** chống đếm khung. Trên nhãn train, P(trước) là 0,72 ở vị trí 0 của đoạn và 0,09 ở vị trí 40. Thêm trọng số lớp theo vị trí trong đoạn. AUC tốt nhất của điểm chỉ dựa vào đồng hồ, tính theo trọng số của loss: "trong" 0,595 → 0,505; "trước/sau" 0,865 → 0,507. Áp dụng cho loss CE; loss xếp hạng (b) so cùng số thứ tự khung; loss xếp hạng (a) không được cân bằng.

**Đã kiểm tra:** gradient từ khung tương lai bằng 0; chạy từng khung cho kết quả trùng chạy cả clip; bbox đi cùng crop và lật ảnh; AUC cùng vị trí trùng script cũ (0,8176); trainer, resume, chưng cất và chấm điểm chạy trọn vẹn.

**Chi phí:** 4,18 GMAC mỗi khung có nhãn (`rf9`, đủ A–D), encoder cũ 20,26, tức ít hơn 4,8 lần. Tốc độ GPU thật chưa đo.

**Học thuộc 4 clip thật trên CPU:** CE 1,114 → 0,017 sau 30 bước. Chỉ chứng tỏ gradient đúng, không nói gì về AUC. Bị dừng do giới hạn thời gian trước phần chấm ở chế độ eval.

## 9. Có lên được 0,90 không? (2026-12-15)
Đo trên val bằng `tools/ceiling_analysis.py` (nhãn `start ≤ t ≤ end`, mọi khung; trong ngoặc là t ≥ 15). Giả lập dùng nhãn nên là cận lạc quan.

| Tỉ lệ video được sửa hết lỗi ranh giới và non-ego | AUC |
|---|---|
| 0% | 0,8564 (0,8387) |
| 33% | 0,8959 (0,8848) |
| 50% | 0,9091 (0,9008) |
| 100% | 0,9558 (0,9542) |

- **Thiếu dữ liệu:** nửa số video (1.450 / 1.497) 0,8200 / 0,8178; đủ 2.947 video 0,8490 (1 góc nhìn): khoảng +3,0 điểm khi gấp đôi.
- **Ensemble gần như không giúp:** 5 bộ điểm 0,8623, chỉ +0,6. Điểm yếu nằm ở đặc trưng chứ không phải nhiễu khi train.
- **Làm mượt điểm:** nhân quả 5 khung 0,8609 nhưng AUC cùng vị trí giảm (0,8176 → 0,8095); hai chiều 11 khung 0,8719 và cùng vị trí 0,8305. Thông tin tương lai có ích thật.
- **Tài liệu:** không tìm thấy bài nào đạt 90 với khung chuẩn; cao nhất 88,4 (DAPT-VideoMAE-L, arXiv 2507.09338). MOVAD (2302.10719): thêm LSTM 74,46 → 79,21, nhưng nền chỉ nhìn 3 khung; 320×240 → 640×480: 80,09 → 82,17.

**Kết luận:** bản v2 hiện tại chưa có cơ sở để đạt 0,90. Thiếu hai đòn bẩy: độ phân giải và dữ liệu. Bổ sung vào thang: bước 1b tăng đầu vào 112 → 224 (khoảng 4 × 4,18 = 16,7 GMAC/khung, vẫn dưới encoder cũ 20,26; cần dựng cache mới); bước dữ liệu: thêm video lái xe, nếu người dùng chấp nhận định nghĩa C4 tương ứng. Phải lọc video trùng với DoTA test trước khi dùng.
