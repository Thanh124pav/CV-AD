# Kết quả lặp layer và khuếch đại patch — hai phương án độc lập

DrivoR gốc,12 layer; quét layer9–12. Giữ nguyên trọng số,577 candidate/context, candidate generator và oracle.29 cảnh validation chọn cấu hình;39 cảnh test cũ dùng đánh giá. Tập test này đã dùng trong các nghiên cứu trước, nên đây là đánh giá development, chưa phải benchmark độc lập mới.

Patch quan trọng: abs(activation × gradient) cộng theo kênh, từ margin giữa hai candidate được scorer hiện tại xếp đầu. Không dùng oracle/ảnh tương lai để tạo mask. Chọn riêng10/25/50% patch mỗi camera; hệ số1.25/1.5/2.0. Random17/random29 cùng số patch và toàn bộ patch là đối chứng. Không có cấu hình vừa lặp vừa khuếch đại.

| Cấu hình | Valid-only OOC accuracy | OOC accuracy | Top1 regret |
|---|---:|---:|---:|
| clean | 57.26% | 70.86% | 0.0593 |
| repeat_l9 | 39.74% | 54.31% | 0.1616 |
| repeat_l10 | 47.34% | 63.83% | 0.0871 |
| repeat_l11 | 52.09% | 66.69% | 0.0711 |
| repeat_l12 | 43.03% | 59.18% | 0.1089 |
| gain_critical_l9_a2.0_p0.25 | 57.94% | 71.05% | 0.0780 |

| gain_random17_l9_a2.0_p0.25 | 59.62% | 72.31% | 0.0541 |
| gain_random29_l9_a2.0_p0.25 | 59.91% | 72.46% | 0.0536 |

Lựa chọn validation: {"recurrence": "repeat_l11", "amplification": "gain_critical_l9_a2.0_p0.25"}

## So sánh đã chọn trên test

- recurrence_vs_clean: quality Δ=-5.174 điểm%, CI95% [-6.439, -1.951]; regret Δ=+0.01184, CI95% [-0.01514, +0.02803].
- amplification_vs_clean: quality Δ=+0.682 điểm%, CI95% [-2.164, +6.971]; regret Δ=+0.01879, CI95% [-0.03550, +0.04599].
- amplification_vs_gain_random17_l9_a2.0_p0.25: quality Δ=-1.676 điểm%, CI95% [-3.323, +1.210]; regret Δ=+0.02398, CI95% [-0.03431, +0.05581].
- amplification_vs_gain_random29_l9_a2.0_p0.25: quality Δ=-1.970 điểm%, CI95% [-3.458, +1.367]; regret Δ=+0.02442, CI95% [+0.00037, +0.04662].
- amplification_vs_gain_all_l9_a2.0: quality Δ=+2.367 điểm%, CI95% [+1.947, +2.665]; regret Δ=-0.00350, CI95% [-0.03258, +0.00131].

CI bootstrap4000 toàn log (chỉ3 log test); không coi mọi cặp trajectory độc lập. Valid-only OOC loại cả hai tập native và cặp oracle bằng nhau. Mức cải thiện thực dụng tham chiếu+2điểm% và regret không xấu hơn.

## Cơ chế kiến trúc

Sau layer12, chỉ sửa patch không thể truyền sang scene token scorer đọc, vì không còn attention: clean và gain phải trùng. Sau layer11, attention layer12 nhận LayerNorm theo token nên nhân toàn bộ vector patch bằng số dương gần như bị triệt tiêu (khác biệt epsilon/số học nhỏ). Sau layer9/10 vẫn có các cập nhật residual và attention kế tiếp để thay đổi truyền sang scene token. Cơ chế này chỉ áp dụng phép nhân vô hướng lên vector patch của kiến trúc hiện tại; không khẳng định mọi kiểu tăng cường đều vô hiệu.

Lặp layer áp dụng block_l lần thứ hai lên toàn bộ chuỗi gồm scene/prefix/patch rồi đi tiếp l+1. Đây là thêm phép biến đổi với trọng số chia sẻ, không bảo đảm thêm thông tin thị giác. Hiệu quả ranking và regret trong bảng là phép kiểm chứng thực tế.

Raw outputs: mỗi token.npz; mọi depth/dose: REPORT.md, metrics.json; protocol.json, selection.json, SELECTED_TEST_PAIRED.json, MECHANISM_AUDIT.json.

## Insights từ hai nhánh riêng

1. Lặp nguyên block với trọng số frozen làm giảm quality ở cả4 layer được thử. Layer11 tốt nhất trên validation vẫn giảm5.17điểm% quality ở test; CI95%[-6.44,-1.95]. Vì vậy thêm một lần xử lý bằng cùng block không tương đương sử dụng tín hiệu thị giác tốt hơn trong phép thử này. Chưa kiểm tra việc train lại block recurrent hoặc thêm gate/residual nhỏ.
2. Khuếch đại patch có phụ thuộc vị trí trong mạng: layer11 gần như bị LayerNorm triệt tiêu, layer12 bị ngắt đường truyền patch→scene; layer9/10 mới có hiệu ứng đáng kể. Đây là cơ chế quan sát được, không chỉ kết quả ranking thấp.
3. Mask saliency hiện tại đo độ nhạy quyết định, không bảo đảm đó là tín hiệu có ích/correct. Cấu hình quan trọng được validation chọn tăng0.68điểm% nhưng regret xấu hơn; hai mask random cùng diện tích đạt59.62/59.91% quality so với57.94% của saliency và57.26% clean. Chưa có bằng chứng lợi ích riêng của việc nhắm đúng patch quan trọng theo proxy này. Không chọn lại phương pháp theo những kết quả test này; đây là đối chứng chẩn đoán.
4. Dữ liệu raw lưu saliency từng layer và điểm577 candidate của124 cấu hình/cảnh để sau này xây dựng label chọn layer cho regressor. Nếu fit regressor, cần dùng train/validation riêng và test log mới; không train trên39 cảnh test đã đọc.
