# Brute-force tương tác patch: pattern nào giúp scoring đúng hơn?

Đã hoàn tất: 300 cảnh/100 log; 239.460 cấu hình ảnh đã đo, 17.760 đối chiếu cặp. Chạy bổ sung đủ 24 cảnh development ×681 cấu hình cặp ở9mức =16.344 hàng, trong đó4.344 tái sử dụng sau khi baseline khớp chính xác và12.000 cấu hình mới thực sự được đưa qua scorer.

**Phân tích này là khám phá hồi cứu.** Kết quả test của nghiên cứu gốc đã mở trước khi đặt các đối chiếu mới này. Không dùng nó như một kiểm định độc lập cho thuật toán A mới. Phương pháp gốc và primary endpoint được giữ nguyên.

## Kết quả nghiên cứu gốc đã hoàn tất

Bộ chọn profile theo cảnh: quality accuracy55,191%→57,259%, tăng2,068điểm phần trăm, CI95%[1,341;2,850] trên140cảnh đủ cặp hợp lệ thuộc50log test. Native accuracy tăng1,674pp; regret không tăng vượt biên khóa trước và tỉ lệ chọn không hợp lệ giữ nguyên. Raw single-stage CEM PDMS trên24cảnh,3seed tăng0,002209 (CI[0,000773;0,003891]); transfer GTRS chưa có bằng chứng gain rõ vì CI đi qua0. Đây là kết quả của bộ chọn gốc, không phải của các công thức brute-force bên dưới.

## 1. Không cần mặc định điều khiển cả năm patch

Trong từng cảnh, biết GT để chọn cấu hình có accuracy cao nhất nhưng không tăng regret, không làm native accuracy giảm quá1pp và không tăng lựa chọn không hợp lệ. Đây là trần tìm bằng oracle, không phải thuật toán triển khai.

| Tối đa số patch thay đổi | Trần gain train(pp) | Trần gain validation(pp) | Test hồi cứu(pp) |
|---|---:|---:|---:|
| 1 | 2.307 | 2.377 | 2.697 |
| 2 | 3.355 | 3.841 | 4.071 |
| 3 | 4.112 | 4.969 | 4.902 |
| 4 | 4.374 | 5.303 | 5.326 |
| 5 | 4.508 | 5.463 | 5.504 |

Cho phép tối đa3patch giữ khoảng91% trần gain trung bình trên cả train vàvalidation, so với cho phép cả5. Vì vậy có cơ sở để thử tìm kiếm thưa trên2–3patch rồi mở rộng khi cần. Các nhóm có số cấu hình khác nhau; đây là phân tích cơ hội tìm kiếm, không tự chứng minh tương tác bậc3 là nguyên nhân.

## 2. Cấu hình blur+sharpen hỗn hợp xuất hiện nhiều ở optimum, nhưng không phải công thức chung

Trong các optimum được chọn bằng oracle, mixedsign chiếm57/83cảnh train và43/52cảnh validation. Tuy nhiên mixed có nhiều cấu hình hơn. Tôi đã kiểm soát: cùng vị trí, cùng số patch, cùng độ lớn1, cùng số lần đánh giá. Với mỗi tập vị trí, đối chiếu hai cấu hình đồng dấu với hai cấu hình mixed; mixed lấy trung bình200lần chọn cấu hình trước khi bootstrap theo log.

| Số patch | Mixed−đồng dấu train(pp) | CI95% | Validation(pp) | CI95% |
|---|---:|---|---:|---|
| 2 | -0.129 | [-0.432; 0.115] | -0.106 | [-0.468; 0.337] |
| 3 | -0.085 | [-0.397; 0.191] | -0.246 | [-0.985; 0.349] |
| 4 | -0.132 | [-0.530; 0.205] | 0.012 | [-0.491; 0.528] |
| 5 | -0.461 | [-1.110; 0.047] | -0.127 | [-0.627; 0.402] |

Các CIdevelopment đi qua0. Do đó chưa có quy tắc “cứ trộn làm mờ và làm sắc là tốt hơn”. Lợi ích phụ thuộc cảnh và các patch được chọn. Test hồi cứu có vài đối chiếu dương nhưng không dùng chúng để thay thế kết luận khám phá từ development.

Profile ternary đứng đầu theo trung bình train là[0,+1,0,0,+1]: train+0.412pp nhưng validation-0.115pp. Thứ tự F1–F5 là thứ tự độ nhạy, không phải cùng vật thể/ngữ nghĩa giữa các cảnh. Một công thức mức độ cố định không tổng quát tốt.

## 3. Có tương tác làm đổi chất lượng thật, nhưng tình huống hai riêng lẻ đều hại mà ghép lại có lợi là hiếm

Định nghĩa tương tác accuracy: ΔQab−ΔQa−ΔQb. Chỉ số ranking/accuracy bản thân đã phi tuyến, nên tôi thêm đối chứng ở tầng score: s_add=s0+(sa−s0)+(sb−s0), sau đó tính accuracy của s_add bằng cùng GT. Chênh lệch Q_actual−Q_add tách phần không giải thích được chỉ bằng cộng các vector score riêng lẻ.

Trên development, có1/83cảnh train và0/52validation đáp ứng điều kiện mạnh: hai thay đổi đơn lẻ đều không tăng accuracy, phối hợp tăng≥1pp, đồng thời qua guard. Trên tập test đã mở có7/140cảnh. Các trường hợp này vẫn vượt additive-score null; chúng có thật nhưng chưa đủ phổ biến để làm cơ chế duy nhất cho A.

Ví dụ train1169dfe32c9158c2, blurF1 vàF4:

| Can thiệp | Thay đổi accuracy(pp) |
|---|---:|
| ChỉF1 | −1,002 |
| ChỉF4 | −0,952 |
| F1+F4 thực tế | +3,498 |
| Cộng score của hai thay đổi riêng lẻ | −1,886 |

Phần chênh giữa thực tế và đối chứng cộng score là+5,384pp. Native accuracy tăng1,141pp, regret giảm0,01044. Đây là một ví dụ được chọn từ train để minh họa, không phải gain trung bình. Hai patch này kề nhau cùng camera; chúng có thể là hai phần của cùng một cấu trúc ảnh, chưa xác nhận là hai vật thể/ngữ nghĩa độc lập.

Tính trên toàn bộ cấu hình đa patch, độ lệch accuracy tuyệt đối giữa actual và additive-score null trung bình khoảng1,10pp(train),1,19pp(validation). Tương tác có thể giúp hoặc hại: trên validation,24,3% cấu hình có actual tốt hơn null ít nhất0,5pp,23,7% kém hơn ít nhất0,5pp. Các tỉ lệ được tính trung bình trong từng cảnh; cấu hình không được coi là mẫu độc lập.

## 4. Quét mức độ mịn hơn có giúp, nhưng phần gain thêm tương đối nhỏ

Thêm bước0,25:9mức từ−1đến+1, quét tất cả10cặp, các patch còn lại giữ nguyên. 681cấu hình duy nhất/cảnh; guard như trên. Trong24cảnh,22cảnh có quality metric (15train,7validation).

| Nhóm | Trần gain5mức(pp) | Trần gain9mức(pp) | Phần tăng thêm(pp) | Số cảnh tăng thật |
|---|---:|---:|---:|---:|
| train | 2.558 | 2.831 | 0.273 | 12/15 |
| val | 2.126 | 2.207 | 0.081 | 4/7 |

Ở validation, gain thêm chỉ khoảng0,081pp. Điều này gợi ý nên dành ngân sách đầu tiên cho việc chọn đúng patch và cấu hình theo cảnh, rồi mới refine mức độ quanh các vùng tốt; chưa có lý do brute-force mức cực mịn ở mọi nơi. Trần9mức có nhiều cấu hình hơn, không phải gain triển khai.

## 5. Đặc trưng nào giúp dự đoán can thiệp có lợi?

Thử một mô hình hồi quy nhỏ, giữ cấu hình cố định,5fold tách theo log trên train. Đầu vào không có GT/future. So sánh ba nhóm feature: chỉ mức can thiệp và chỉ số patch; thêm edge/Sobel, độ nhạy, tương quan đáp ứng, khoảng cách/camera; cuối cùng thêm phản ứng score/risk của chính scorer sau can thiệp.

| Nhóm feature | Giảm MSE so với dự đoán gain=0: trainOOF | Validation | Test hồi cứu |
|---|---:|---:|---:|
| levels_only | -1.34% | -0.12% | 0.19% |
| levels_and_cv | -0.88% | 1.37% | -0.89% |
| levels_cv_and_response | 1.75% | 13.12% | 12.03% |

Mức blur/sharpen và thống kê CV đơn giản chưa đủ để dự đoán gain ổn định. Phản ứng của scorer giúp dự đoán tốt hơn trên validation trong phép thử này. Chỉ số trên là giảm sai số bình phương dự đoán gain, không phải accuracy tăng tương ứng; đây là diagnostic exploratory, chưa phải kiểm định gain của thuật toán mới. Chưa chứng minh một luật cạnh/độ sáng/khoảng cách duy nhất tổng quát tốt.

## Hướng A được gợi ý từ pattern

1. Dựa trên trạng thái hiện tại và phản ứng probe của scorer, chọn ít patch và tập hướng điều chỉnh có triển vọng; không gán sẵn một mức cho mỗi thứ hạngF1–F5.
2. Dùng tác động đơn lẻ làm khởi tạo, cộng thêm mô hình residual tương tác cặp. Không mặc định mọi tương tác là có lợi.
3. Tìm kiếm ban đầu trên2–3patch ở mức coarse, giữ identity làm phương án dự phòng; refine bước0,25 quanh vùng tốt.
4. Học dự đoán quality/regret/native từ các log train; oracle guards ở đây chỉ dùng khám phá, không thể dùng GT để lọc ở runtime.
5. Đánh giá A mới trên các log chưa tham gia lựa chọn phương pháp; tập test cũ giờ chỉ dùng hồi cứu cho các giả thuyết mới.

Đây là hướng thiết kế có căn cứ, chưa phải lời khẳng định đã tìm được công thức tối ưu. Bộ chọn gốc đã có gain test; các cơ chế mới được giữ riêng để tránh nhập kết quả khám phá thành kết quả xác nhận.

## Hình landscape và dữ liệu tái lập

Mỗi trục là mức can thiệp lên một patch; các patch còn lại giữ nguyên. Đỏ là accuracy tăng, xanh là giảm. Chấm đen là ảnh gốc; ô xanh lá là cấu hình train minh họa chọn bằng oracle. Panel giữa dùng additive-score null; panel phải là phần dư actual−additive.

![Landscape tương tác](../../runs/cv_deep_20261209/patch_interaction_bruteforce_20261212/fine9/analysis/pair_landscape_1.png)

Ví dụ hình: hai vùngF3/F4 ở vùng mặt đường phía trước. Ở một số khoảng mức độ, blur phối hợp giúp rõ rệt; sharpen cả hai lại làm xấu đi. Đây là quan sát trên một cảnh được chọn để minh họa, chưa phải luật cho mọi vùng mặt đường.

Thư mục kết quả: `runs/cv_deep_20261209/patch_interaction_bruteforce_20261212/`.

- `DISCOVERY_PROTOCOL.json`: phạm vi hồi cứu, định nghĩa đối chiếu và guard.
- `EXTRACT_DONE.json`: parity GPU/CPU trên dữ liệu tổng hợp có ties và3cảnh thật; dữ liệu không nội suy.
- `exact_pair_interactions.csv`, `PATTERNS.json`:17.760 đối chiếu cặp và thống kê theo split.
- `BUDGET_MATCHED.json`: đối chứng cùng ngân sách/vị trí/số patch/biên độ.
- `additive_null/RESULTS.json`, `pair_nonadditivity.csv`: đối chứng cộng score.
- `fine9/PROTOCOL.json`, `fine9/RESULTS.json`, `fine9/scenes/`: 24cảnh,9mức, rawscore,GTmetric và hash mã.
- `PREDICTABILITY.json`, `EXPLORATORY_TREE.txt`: kiểm tra khả năng dự đoán và cây diễn giải train; không dùng nhánh cây như luật đã xác nhận.

Các chương trình nằm trong `experiments/cv_deep/patch_*.py`. Không sửa PRECOMMIT/selection/predictions của nghiên cứu gốc. Chưa xác minh split huấn luyện của checkpoint; không suy diễn khả năng tổng quát vượt ngoài các log đã đánh giá.
