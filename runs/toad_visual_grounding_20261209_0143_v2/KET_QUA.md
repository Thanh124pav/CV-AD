# Kết quả sơ bộ đã chạy thực tế

Đã hoàn tất cả hai proposal tại `/mnt/data/thanhpv/CV-AD`, cùng các kiểm tra bổ sung khi không đạt tiêu chí ban đầu.

- **Dữ liệu:** 157 cảnh NAVSIM navtrain, chia 89 train / 29 validation / 39 test theo 7 / 2 / 3 log khác nhau. Test chỉ held-out đối với head mới; chưa bảo đảm chưa xuất hiện trong pretrained training.
- **Thí nghiệm:** bank chung 577 trajectories/cảnh; 201 candidates/cảnh được chọn trước để tính oracle; **31.557 nhãn canonical**, **72 head/đối chứng**, 3 training seeds.
- **Metric:** NAVSIM-v2 **raw single-stage PDMS**, không phải EPDMS hai giai đoạn. Đã kiểm tra từng scene với evaluator chính thức.

## Proposal 1: chưa được xác nhận

Corridor readout hơn random control **+3,02 điểm % OOC accuracy**, CI 95% **[−0,04; +6,47]**: tín hiệu còn chưa chắc chắn. So với global control, OOC **−2,72 điểm %**, và native accuracy giảm **10,61 điểm %**, không đạt tiêu chí chung. Sharpen vùng corridor cũng không cải thiện scorer gốc.

Làm mờ corridor gây suy giảm rõ hơn control dịch ngang, nên mô hình đang sử dụng thông tin thị giác ở các vùng này. Chưa có bằng chứng cơ chế “thiếu/mất biểu diễn decision-critical” như giả thuyết ban đầu; mask vẫn chỉ là proxy hình học.

## Proposal 2: truncation không đem lại lợi ích thực tiễn được xác nhận

Với expanded supervision, depth chọn bằng validation kém full-depth control:

| Mô hình | Chênh lệch OOC accuracy | CI 95% theo cảnh |
|---|---:|---:|
| DrivoR backbone | −2,12 điểm % | [−4,46; +0,33] |
| GTRS scorer decoder | −4,07 điểm % | [−8,54; −0,01] |

Native-only GTRS có +0,53 điểm %, CI [−2,20; +2,80], nên **chưa kết luận**, không phải kết quả dương đã xác nhận. Probe RGB tốt hơn ở lớp sớm nhưng object-center AP tốt hơn ở lớp cuối; không thể suy từ khả năng tái tạo ảnh sang ranking tốt hơn.

## Các kiểm tra bổ sung đã thực hiện

Đã chạy component recomposition, trajectory/ego-only head, scene shuffling, early+late readout, và fixed-reference/single-query context. Không biến thể nào qua đầy đủ gate validation về OOC gain, bảo toàn native và giảm regret.

Phát hiện đáng chú ý: full-depth trajectory-conditioned head đạt OOC ranking cao hơn scorer gốc, nhưng regret validation xấu hơn. Head chỉ dùng trajectory/ego vẫn xếp hạng được nhiều cặp nhưng thường chọn top-1 có metric nhân bằng 0. Hướng tiếp theo đáng kiểm tra là **giữ full-depth và tập trung supervision vào lỗi top-1**, xác nhận trên log mới; đây chưa phải phương pháp đã được chứng minh.

## Downstream và giới hạn

Đã chạy original DrivoR TOAD và portable CEM control cho GTRS trên 157 cảnh. Test single-stage PDMS: DrivoR native **92,22 → 92,43** sau TOAD; GTRS **90,24 → 90,30** sau portable CEM. Không tuyên bố đây là tái lập bảng benchmark của paper.

SparseDriveV2 đã chạy native inference/evaluation trên dữ liệu thực. So sánh OOC scorer gốc còn **blocked** vì cần latent path/velocity; không tự tạo adapter rồi coi là scorer gốc.

Chi tiết, paired CI theo scene/log, checkpoint, số liệu thô, biểu đồ và lệnh tái lập nằm trong [FINAL_REPORT.md](FINAL_REPORT.md). Chỉ có 3 test logs, nên các kết luận đều là sơ bộ.
