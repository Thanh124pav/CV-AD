# Diễn giải confidence và tương tác vùng ảnh
26 cảnh / 26 log; 2028 lần đánh giá ảnh × full trajectory bank.

Các vùng được chọn dựa trên thay đổi margin điểm, không dùng ground truth. Sự nhạy với can thiệp không tự chứng minh model hiểu đúng vùng ảnh.

![Dose response](figures/dose_response.png)

## Thay đổi confidence có hướng
Can thiệp | ΔNOC (pp) | ΔDAC (pp) | ΔDDC (pp) | đổi top1 % | ΔGT winner ×100 (nếu có nhãn)
---|---:|---:|---:|---:|---:
dose_high_-0.25 | -0.007 | -0.065 | -0.102 | 34.6 | 0.02
dose_high_-1.0 | -0.324 | -0.494 | -0.873 | 73.1 | -0.32
dose_high_0.25 | -0.003 | 0.044 | 0.076 | 34.6 | 0.02
dose_high_1.0 | -0.026 | 0.105 | 0.200 | 53.8 | -0.31
dose_low_-0.25 | 0.000 | -0.000 | 0.000 | 0.0 | 0.00
dose_low_-1.0 | 0.000 | -0.000 | 0.000 | 0.0 | 0.00
dose_low_0.25 | 0.000 | -0.000 | -0.000 | 0.0 | 0.00
dose_low_1.0 | 0.000 | -0.000 | -0.000 | 0.0 | 0.00
dose_random_-0.25 | -0.002 | -0.001 | -0.004 | 3.8 | 0.00
dose_random_-1.0 | -0.013 | -0.008 | -0.000 | 26.9 | -0.02
dose_random_0.25 | 0.001 | -0.000 | 0.004 | 3.8 | 0.00
dose_random_1.0 | 0.005 | -0.002 | 0.014 | 3.8 | 0.00
global_-0.5 | -0.159 | -0.257 | -0.503 | 65.4 | 0.22
global_0.5 | -0.017 | 0.105 | 0.190 | 50.0 | -0.29
scale7_high_-0.5 | -0.019 | -0.115 | -0.178 | 53.8 | 0.06
scale7_high_0.5 | -0.014 | 0.049 | 0.064 | 42.3 | 0.00
scale7_low_-0.5 | 0.000 | 0.000 | 0.000 | 0.0 | 0.00
scale7_low_0.5 | 0.000 | -0.000 | -0.000 | 0.0 | 0.00
scale7_random_-0.5 | -0.004 | -0.002 | -0.008 | 7.7 | 0.00
scale7_random_0.5 | 0.004 | 0.001 | 0.007 | 7.7 | 0.00

Đổi index top1 có thể chỉ là đổi giữa hai trajectory gần như trùng nhau. DEEP_ANALYSIS.json báo thêm ADE/FDE lựa chọn cũ-mới và tỷ lệ ADE≥0.5m, FDE≥1m; không diễn giải mọi lần đổi index là đổi hành vi lớn.

GT winner chỉ tính khi cả lựa chọn cũ và mới đã có nhãn; không đồng nhất với toàn bộ số lần đổi lựa chọn. ΔGT là điểm trên ảnh gốc: blur/sharpen không thay đổi thế giới thực.

## Tương tác
Chi tiết từng cặp trong DEEP_ANALYSIS.json gồm tác động A một mình và A khi B thay đổi, đảo dấu margin, và nonadditivity cả logits lẫn xác suất. Nonadditivity ở logits giúp kiểm tra hiệu ứng không chỉ đến từ sigmoid.

## Các trường hợp minh họa

![2d75794cf4d1576a](figures/2d75794cf4d1576a.png)

![3afb3fe41b9552b6](figures/3afb3fe41b9552b6.png)

![28298d6d79425d6f](figures/28298d6d79425d6f.png)
