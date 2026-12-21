# So với quá khứ có ích thật không? (2026-12-16)
160 video val, layer3 của encoder cũ, đặc trưng gộp toàn khung, bộ phân loại tuyến tính, 5-fold theo video, so cùng ô (không căn chỉnh). Khoảng: bootstrap 95% theo video.

| Đầu vào | AUC | AUC cùng vị trí | AUC, chỉ khung t ≥ 4,4 s |
|---|---|---|---|
| Chỉ số thứ tự khung | 76,8 | 40,3 | 70,8 |
| z (cảnh hiện tại) | 79,5 | 75,5 | 82,7 |
| z + số thứ tự khung | 83,5 | 75,5 | 83,0 |
| z + 1 s + 4 s | 84,5 | 75,4 | 83,5 |
| z + 0,5 s + 1 s + 4 s | 84,7 | 75,3 | 83,6 |

- z+1s+4s so với z: AUC +5,0 [+3,4; +6,6] nhưng **AUC cùng vị trí −0,1 [−1,6; +1,3]**. Mức tăng có được là nhờ lộ vị trí khung ở đầu video, không thấy phần tăng nhờ nhìn cảnh.
- **Rút lại** kết luận "+4,7 điểm, so với quá khứ có ích" trong `proposed_method_final.md`: phép thử 60 video đó không kiểm tra lối tắt này.
- Mốc ngắn 0,3 s: vùng 1 s sau khi kết thúc +0,3 [−0,2; +0,7]; mốc 0,5 s: +0,3 [−0,1; +0,7]. Không đạt tiêu chuẩn chốt trước, không thêm.
- z+1s+4s làm vùng 1 s sau khi kết thúc **giảm** 1,8 [−3,6; −0,1].
- Giới hạn: encoder không được train cùng khối so sánh, đặc trưng gộp, bộ phân loại tuyến tính. Không chứng minh [B] vô ích khi train trọn vẹn, nhưng hiện không còn bằng chứng nào ủng hộ nó.

`tools/lag_probe_extract.py`, `tools/lag_probe_fit.py`, `tools/lag_probe_clock.py`, `tools/tolerance_auc.py`.
