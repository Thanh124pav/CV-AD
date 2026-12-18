# Giữ nguyên pattern quan trọng, làm mờ phần còn lại

**Đã chạy trên 12 log phát triển và 103 cảnh thuộc 14 log khác.** Chỉ development được dùng để chọn cấu hình; sau đó giữ nguyên cấu hình cho confirmation. Đây là log đã dùng ở các nghiên cứu trước, không phải holdout mới.

## Đúng ý tưởng can thiệp

Ảnh không được làm sắc thêm. Phần bên trong vùng được giữ có pixel nguyên vẹn; phần khác được trộn với Gaussian blur ở mức0.25/0.5/1 và sigma3/7. Biên vùng feather8px. Thử giữ top1/2/4 vùng quan trọng; đối chứng giữ cùng số vùng low/random và blur toàn ảnh. Nhánh riêng thay đổi mức blur của hai pattern quan trọng A/B trong cùng ảnh, gồm giữ A và làm mờ B hoặc ngược lại.

Mỗi cảnh chỉ dùng ảnh hiện tại, ego và trajectory bank cố định. Importance lấy từ phép đo sensitivity ảnh sạch, không dùng oracle. Quét156 cấu hình/cảnh trên26 cảnh ban đầu; cấu hình chính được chọn từ12 log development. Các cảnh khác chỉ chạy cấu hình đã chọn và đối chứng.

## Kết quả chính trên confirmation

Phương pháp | accuracy trajectory tốt/tốt hơn % | regret ×100 | số cảnh/log
---|---:|---:|---:
clean | 51.21 | 8.87 | 103/14
keep_high_k4_s3_b0.5 | 51.07 | 8.85 | 103/14

![Kết quả và khoảng tin cậy](../../runs/cv_deep_20261209/relative_blur_20261211/figures/confirmation.png)

Quality chỉ tính cặp OOC đều hợp lệ, oracle khác nhau; regret chỉ dùng candidate đã có nhãn oracle, trong khi model vẫn được chấm trên toàn bank. CI bootstrap theo log, không coi hàng nghìn cặp trajectory là mẫu độc lập.

## Diễn giải gain

- Nhánh **keep**, cấu hình `keep_high_k4_s3_b0.5`: Δaccuracy **-0.14 điểm %**, CI95% [-0.46, +0.18]; Δregret **-0.02**, CI95% [-0.40, +0.31].
  Chưa có bằng chứng tăng accuracy ổn định trên confirmation; không dùng cấu hình thắng riêng từng cảnh để gọi là gain.

- Nhánh pair: không có cấu hình vượt gate development; giữ baseline.

## Ảnh can thiệp minh họa

![Giữ pattern và blur nền](../../runs/cv_deep_20261209/relative_blur_20261211/figures/image_intervention.png)

## Confidence và tương tác

Giữ4 vùng quan trọng vẫn đổi index trajectory đứng đầu ở42/103 cảnh;14/103 cảnh đổi sang đường lệch ADE≥0.5m. Điều này xác nhận có tác động lên quyết định, nhưng không tự là cải thiện.

Trên top8 trajectory ban đầu, confidence NOC/DAC/DDC giảm trung bình0.038/0.134/0.473 điểm %. Sai số dự đoán NOC/DAC chưa cải thiện đáng tin cậy. Với73 cảnh thuộc12 log có đủ nhóm hợp lệ và vi phạm vùng đường, độ tách DAC giảm0.89 điểm %, CI95%[-1.63,-0.02]. Giữ các vùng làm score nhạy nhất chưa đảm bảo giữ đủ tín hiệu phân biệt rủi ro.

So với blur toàn ảnh, giữ4 vùng quan trọng tăng accuracy0.88 điểm %, CI95%[+0.24,+1.58]; nhưng so với ảnh gốc không gain. Điều này cho thấy mask tìm được giữ lại tín hiệu hữu ích, chưa cho thấy phần bị blur là nhiễu có hại.

## Mức blur có thể phụ thuộc scene

Phân tích hồi cứu thêm ở FACTORIAL_REPORT.md quét156 cấu hình trên26 cảnh đầu. Ở12 cảnh đủ cặp chất lượng trong14 log confirmation đầu tiên, chọn cấu hình A/B tốt nhất riêng từng cảnh bằng oracle có mức tăng trung bình7.24 điểm %, sau ràng buộc regret không xấu hơn và native accuracy giảm tối đa1 điểm %. 9/12 cảnh có mức tăng ít nhất2 điểm %. Đây là upper bound có dùng ground truth để lựa chọn và có thiên lệch do thử nhiều cấu hình, không phải gain của một policy khả dụng. Không được ngoại suy7.24 điểm % cho toàn bộ103 cảnh.

Dấu hiệu này gợi ý chọn blur theo scene là hướng có thể kiểm thử. Chưa chứng minh một model có thể dự đoán cấu hình đó từ ảnh hiện tại. Cấu hình primary đã khóa không thay đổi sau phân tích này.

Nếu nhánh pair chọn A=0, B=background thì can thiệp tương đương giữ riêng A và blur toàn phần còn lại. Hai nhánh thắng cùng một phép sửa ảnh không phải hai bằng chứng độc lập; cần xem so sánh với giữ cả A/B để đánh giá vai trò tương đối của B.

DIAGNOSTICS.json có chi tiết ΔNOC/DAC/DDC và độ tách confidence hợp lệ−vi phạm, phân rã risk-only/quality-only. RESULTS.json báo mọi đối chứng cho cấu hình đã chọn. Quét mức blur A/B xác định được thay đổi quyết định theo tương quan tín hiệu; chưa tự chứng minh nguyên nhân là quan hệ semantic giữa object.

## Giới hạn

Đây là kiểm thử scorer chọn từ trajectory bank cố định; chưa phải CEM hoặc closed-loop. Chọn cấu hình từ ít log và nhiều mức có thể overfit development; vì vậy kết luận dựa trên confirmation, không dựa điểm development. Giữ vùng quan trọng theo sensitivity model chưa đồng nghĩa giữ toàn bộ tín hiệu an toàn cần thiết. Không thay đổi trọng số.

Phân tích factorial và giới hạn oracle: [FACTORIAL_REPORT.md](../../runs/cv_deep_20261209/relative_blur_20261211/FACTORIAL_REPORT.md).

## Dữ liệu và tái lập

Code: experiments/cv_deep/relative_blur.py, relative_blur_analysis.py. Full logits/scores, protocol, lựa chọn development, đối chứng, CI và validation ở runs/cv_deep_20261209/relative_blur_20261211/. No-op và pixel vùng giữ nguyên đã kiểm tra sai số đúng0.
