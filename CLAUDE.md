# Video-Anomaly-Detection: hướng dẫn cho Claude

**Đọc `docs/HANDOFF.md` trước khi làm bất cứ việc gì.** File đó ghi trạng thái, kết quả, quyết định và việc tiếp theo.

## Quy tắc người dùng đã chốt
- Luôn trả lời bằng **tiếng Việt** (code, lệnh, đường dẫn giữ nguyên).
- **Không dùng trọng số pretrained của bên thứ ba.** "From scratch" = khởi tạo ngẫu nhiên. Được dùng thêm video lái xe khác, nhưng phải lọc trùng với val/test của DoTA trước. Ngoại lệ chỉ để đối chứng (`control_init`, không phải model của dự án): Kinetics-400, và DAPT-VideoMAE-S (người dùng cho phép ngày 2027-01-01).
- Chọn model, siêu tham số và thiết kế **chỉ trên val**. Test chỉ chấm một lần cho mỗi model cuối.
- Không làm mượt điểm số khi đánh giá. Giữ cả video "unknown". Ghi rõ online hay offline.
- **Hỏi trước khi train** và hỏi dùng GPU nào. Không để máy thuê theo giờ chạy không.
- Không kiểm tra trùng lặp DADA/DoTA (người dùng đã bỏ việc này); khi báo số DADA thì ghi "chưa kiểm tra trùng".

## Quy tắc đo
- Mọi lợi ích của memory phải xem bằng **`pm_auc`**, không chỉ AUC: riêng số thứ tự frame, không cần ảnh, đã cho AUC khoảng 0.75-0.78.
- Chỉ so hai số AUC khi cùng frame bắt đầu (MOVAD t >= 4, Simple-TAD t >= 15) và cùng tập (val hay test).
- Không bịa số. Tách rõ phần đã đo với phần suy luận.

Repo này công khai: không commit token, email, checkpoint hay dữ liệu.
