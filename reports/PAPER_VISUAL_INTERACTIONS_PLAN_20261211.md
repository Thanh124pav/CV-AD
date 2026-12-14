# Mở rộng thí nghiệm tương tác thị giác cho paper

Loạt mở rộng đã bắt đầu chạy. Đây là thiết kế và tiến độ, chưa phải kết luận gain. Các kết quả pilot trước đó chỉ dùng để đặt giả thuyết, không được tính lại thành bằng chứng kiểm định mới.

## Câu hỏi cần trả lời

1. Feature nào thay đổi thứ tự trajectory, nằm ở camera/vị trí nào, và tác động có còn khi thu nhỏ vùng can thiệp?
2. Hai feature có cùng hướng tác động hay đối nghịch? Khi thay đổi các feature xung quanh, cùng một thao tác blur/sharpen có đổi chiều tác động không?
3. Hiệu ứng đến từ cấu trúc cạnh/chi tiết ảnh hay từ lượng pixel và mức nhiễu? Các vùng ít cạnh hoặc ngẫu nhiên là đối chứng.
4. Có thể chọn mức can thiệp từ thông tin hiện tại để cải thiện scoring trên log mới không? Scoring đổi nhiều tự nó không có nghĩa scoring đúng hơn.
5. Cải thiện có chuyển thành trajectory do CEM chọn tốt hơn, và có chuyển sang scorer thứ hai không?

## Độ đa dạng và chia dữ liệu

100 log mới, 300 cảnh, bốn bản đồ; loại toàn bộ log đã có trong các nghiên cứu can thiệp trước. Mỗi log chọn ba cảnh cách nhau ít nhất 8 giây, ưu tiên khác biệt về tốc độ hiện tại, số actor hiện tại và thời điểm trong log. Không chọn cảnh theo gain.

| Tập | Log | Cảnh | Mục đích |
|---|---:|---:|---|
| Train | 30 | 90 | Học cách chọn profile can thiệp |
| Validation | 20 | 60 | Chọn mô hình/ngưỡng và profile cố định |
| Official NAVSIM navtest | 50 | 150 | Kiểm định cuối, đóng outcome đến khi dự đoán đã cố định |

| Bản đồ | Train | Validation | Test |
|---|---:|---:|---:|
| Las Vegas | 39 | 21 | 45 |
| Boston | 30 | 21 | 48 |
| Singapore | 15 | 15 | 27 |
| Pittsburgh | 6 | 3 | 30 |

Đơn vị độc lập chính của kiểm định là log: 150 cảnh test tương ứng 50 log, không phải 150 quan sát hoàn toàn độc lập. Hàng triệu cấu hình ảnh cũng không được tính thành hàng triệu scenario độc lập. Chưa xác minh được split dùng để huấn luyện checkpoint nguồn; official navtest không tự động chứng minh checkpoint chưa từng thấy các log đó.

## Độ phủ vị trí và tổ hợp

- Mọi cảnh: quét toàn ảnh của cả bốn camera, 1.008 cửa sổ 56×56, thử cả blur và sharpen. Top 5 vùng không chồng lấn chọn theo độ thay đổi scoring, không dùng ground truth.
- 48 cảnh đã chọn trước: thêm toàn bộ lưới 28×28, 3.936 cửa sổ/cảnh.
- Sáu cảnh đã chọn trước: thêm toàn bộ lưới 14×14, 15.744 cửa sổ/cảnh.
- Mọi cảnh: 355 profile chung. Bao gồm đủ 243 tổ hợp ba mức của năm feature và 125 dòng thiết kế trực giao năm mức, phủ mọi tổ hợp của bất kỳ ba feature; loại trùng còn 355.
- 48 cảnh: đủ 3.125 tổ hợp năm mức của năm feature, phân bố 16 train / 8 validation / 24 test.
- Mỗi feature: vùng giữa kích thước 14/28/56, sáu mức can thiệp để kiểm tra đường đáp ứng và phụ thuộc kích thước.
- Mọi cảnh có thêm năm vùng ngẫu nhiên không chồng lấn, cùng 355 profile, làm đối chứng ngân sách.

Mức âm là làm mờ, mức 0 giữ nguyên, mức dương là unsharp masking. Gaussian sigma=3 trong phép quét chính; thay đổi mức trộn tín hiệu, không tuyên bố đã bao phủ mọi toán tử blur hay mọi đặc trưng ngữ nghĩa. Lưới nhỏ toàn ảnh chỉ thử suppression; không so cực đại của nó với lưới 56 như thể cùng phân bố can thiệp.

Tổng thiết kế khoảng 1,26 triệu hàng đánh giá cấu hình ảnh, gồm cả baseline lặp và các phép đối chứng; con số này không phải số mẫu độc lập. Bộ trajectory ban đầu khoảng 513/cảnh, giữ nguyên để so ranking công bằng.

## Đối chứng CV và cơ chế

Trên 48 cảnh dense, so sánh Gaussian, Gaussian giữ nguyên trung bình màu vùng, bilateral; thêm ba kiểu chọn pixel theo Sobel: nhiều cạnh, ít cạnh, ngẫu nhiên. Ba nhóm Sobel dùng đúng 784 pixel và được cân bằng RMS của thay đổi pixel. Điều này giúp tách vai trò cấu trúc ảnh khỏi diện tích và cường độ nhiễu.

Các đầu ra cơ chế gồm:

- Ma trận tương quan tác động của năm feature trên cùng các trajectory.
- Số chiều hiệu dụng của các vector thay đổi scoring; không suy diễn thành số chiều biểu diễn toàn mô hình.
- Với mỗi feature, so sánh blur toàn phần với sharpen toàn phần trong 625 cấu hình của bốn feature còn lại. Ghi mức tác động nhỏ nhất/lớn nhất và tỉ lệ đổi dấu so với ngữ cảnh bốn feature giữ nguyên.
- Phân rã phương sai chính xác theo tương tác bậc 1–5 trên lưới 3.125 cấu hình.
- Phản ứng của score margin và các head risk NOC/DAC/DDC; đường đáp ứng theo mức can thiệp và kích thước vùng.
- Tọa độ top 5, mức tập trung của bản đồ độ nhạy và hình heatmap toàn camera. Những hình minh họa được chọn theo thứ tự manifest, không chọn vì gain đẹp.

Các thống kê này mô tả phản ứng của scorer với can thiệp nhân tạo. Chúng không tự chứng minh hiểu biết ngữ nghĩa hay tính nhân quả của vật thể trong thế giới thực.

## Kiểm định gain

Học một bộ chọn profile theo cảnh trên train, dùng ba bootstrap theo log với seed 11/23/47. Chỉ dùng ảnh/ego hiện tại, đặc trưng vùng và phản ứng score/head; không đưa future hoặc oracle vào đầu vào triển khai. Validation chọn cấu hình; nếu không qua điều kiện thì dùng ảnh nguyên bản. Cảnh không có cặp trajectory chất lượng khác nhau không được bịa thêm nhãn.

Đối chiếu: ảnh gốc, profile cố định chọn từ validation, bộ chọn theo cảnh, profile ngẫu nhiên, ensemble profile critical và ensemble profile vùng ngẫu nhiên.

Chỉ mở oracle test sau khi đã lưu và hash toàn bộ 150 dự đoán test cùng lựa chọn mô hình. Chỉ tiêu chính là độ đúng khi xếp các cặp trajectory ngoài native pool, cả hai đều hợp lệ theo oracle nhưng có PDMS khác nhau: tức là phân biệt đường tốt với đường tốt hơn. Cũng báo cáo native, toàn bộ OOC, regret và tỉ lệ chọn trajectory không hợp lệ.

Bootstrap ghép cặp 5.000 lần theo log. Chỉ kết luận primary gain nếu đồng thời:

- Accuracy tăng ít nhất 0,5 điểm phần trăm và cận dưới CI 95% lớn hơn 0.
- Cận trên CI của tăng regret không quá 0,005 PDMS.
- Cận dưới CI của thay đổi native accuracy không dưới −1 điểm phần trăm.
- Cận trên CI của tăng tỉ lệ chọn trajectory không hợp lệ không quá 0,5 điểm phần trăm.

Kết quả tốt nhất sau khi biết oracle chỉ là trần khả năng mang tính mô tả, không phải gain triển khai. Không đổi primary sang comparator thắng nhất sau khi xem test. Các phân nhóm thành phố/tốc độ/mật độ actor là exploratory.

## Kiểm tra xuống trajectory và scorer thứ hai

24 cảnh test đã chọn trước: CEM gốc, CEM với profile được chọn, CEM với profile ngẫu nhiên; ba seed ghép cặp 2/3/5. Giữ cấu hình optimizer, cân chỉnh score bằng affine dương dựa trên native để kiểm soát ảnh hưởng của thang score lên comfort cost. Đánh giá bằng oracle PDMS chính thức; đây không phải closed-loop.

GTRS-Aug nhận cùng can thiệp ảnh ở vị trí vật lý tương ứng, theo preprocessing chính thức của nó, trên cùng candidate bank. Đây là kiểm tra transfer cụ thể, không phải bằng chứng cho mọi scorer. GTRS không nhìn camera sau; can thiệp chỉ ở camera sau không chuyển sang đầu vào GTRS.

Phương pháp thử 355 profile và quét định vị có chi phí cao. Báo cáo chi phí, không tuyên bố realtime.

## Chạy và tái lập

Thư mục dữ liệu/kết quả: `runs/cv_deep_20261209/paper_visual_interactions_20261211/`.

- `PRECOMMIT.json`, `PRECOMMIT_SHA256.json`: khóa giả thuyết, chỉ tiêu và điều kiện gain trước khi mở outcome test; đây là protocol nội bộ có phiên bản, không phải preregistration ở tổ chức bên ngoài.
- `data/manifest.json`, `data/manifest_sha256.json`: 100 log và 300 cảnh cố định.
- `code_snapshot_v2/`, `CODE_SNAPSHOT.json`, `MODEL_INPUT_HASHES.json`: mã thực thi, revision và hash checkpoint.
- `BLINDED_IMPLEMENTATION_NOTES.json`: các sửa tích hợp trước khi mở test; primary endpoint giữ nguyên.
- `IMPLEMENTATION_SELFCHECK.json`: kiểm tra phủ pixel, tổ hợp, ANOVA trên tín hiệu có đáp án biết trước, chia log và identity.
- `integration_smoke/`: chỉ sao chép cảnh TRAIN để kiểm tra end-to-end; vai trò train/val/test giả tại đây không dùng official test thật và không đi vào báo cáo nghiên cứu.
- `RUN_STATE.json`, `gpu_status.json`, `pipeline_status.json` và các log: tiến độ, job và lỗi nếu có.

Allocation hiện tại 69879 đang chạy GPU. Job nối tiếp 69963 đã được xếp với giới hạn 12 giờ và dependency sau 69879. Job dùng mã cố định, tiếp tục từ checkpoint và chuyển giao đúng các tiến trình của nghiên cứu này để tránh chạy trùng. Dependency không đảm bảo GPU được cấp ngay khi cụm bận.

Khi hoàn tất, pipeline xuất `PRIMARY_RESULTS.json`, `FACTORIAL_RESULTS.json`, `VISUAL_MECHANISMS.json`, `SECONDARY_RESULTS.json`, các CSV/figure và báo cáo `reports/PAPER_VISUAL_INTERACTIONS_20261211.md`. Kết quả âm hoặc không đủ điều kiện vẫn được giữ và báo cáo.
