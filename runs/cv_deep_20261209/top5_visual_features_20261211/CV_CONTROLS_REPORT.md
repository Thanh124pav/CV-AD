# CV controls trên top5 feature

Giữ nguyên top5 đã chọn; không chọn lại bằng ground truth. Mean-preserving Gaussian loại dịch RGB trung bình của can thiệp trước clipping; bilateral làm mượt nhưng ưu tiên giữ cạnh; top/bottom25percent pixel theo Sobel có cùng số pixel nhưng không có cùng năng lượng can thiệp.

Loại can thiệp | response trung bình5 feature/cảnh | RMS thay đổi pixel
---|---:|---:
bilateral | 0.16905 | 0.000325
edge_high25 | 0.21168 | 0.001297
edge_low25 | 0.11794 | 0.000507
mean_preserving | 0.42143 | 0.001792

Không dùng việc edge_high phản ứng mạnh hơn edge_low để kết luận cạnh quan trọng hơn nếu năng lượng sửa pixel khác nhau. Filecsv có cả response/RMS nhằm quan sát, nhưng chuẩn hóa này không thay thế đối chứng khớp năng lượng trong model phi tuyến.

Mean-preserving vẫn có thể thay đổi tương phản và cấu trúc, nên nếu ảnh hưởng còn thì chưa thể gọi toàn bộ là semantic understanding. Nó chỉ giúp loại cách giải thích đơn giản rằng mọi thay đổi là do mức sáng trung bình.

roi_weighted_sum_shift lưu tổng thay đổi RGB có trọng số mask sau clipping. Đây không phải mean đơn giản; không dùng trường này như chứng minh mean sau clipping bằng0.
