# Kiểm chứng giả thuyết gradient ảnh và ranking trajectory

Đã hoàn tất 117 run hợp lệ: 18 run cập nhật vision encoder bằng LoRA và 12 probe đọc feature, 21 run auxiliary-ranking, 24 probe giữ lưới patch ở tầng3/12, 21 run cấp trực tiếp tín hiệu CV quá khứ, 21 run tách độ lớn/dấu biến thiên. Mỗi điều kiện có3 seed (2,3,5). Các run đầu có lỗi context đã cách ly, không tính vào117 run và không dùng để kết luận.

## Dữ liệu và ground truth

- 626 cửa sổ trajectory thực trên12 log:355 train/7log,116 validation/2log,155 test/3log. Các cửa sổ có thể chồng lấn trong cùng log; đơn vị độc lập là log.
- Mỗi cửa sổ có4 camera,8 bước tương lai khoảng0.5–4giây. Đã tải đầy đủ ảnh thật cho tất cả cửa sổ/bước/camera.
- Input: feature ảnh hiện tại hoặc hiện tại+quá khứ, trạng thái ego hiện tại và geometry của trajectory được hỏi. Ảnh/annotation tương lai chỉ làm target/đánh giá.
- It=(I[t+h]−I[t+h−1])/dt với timestamp thật; Ix,Iy là Sobel có dấu trên luminance84×48 rồi gộp12×21. It là biến thiên tại cùng tọa độ pixel camera; có cả ego-motion, vật thể và ánh sáng.
- Bài ranking giữ nguyên157 cảnh gốc (89/29/39 train/val/test),201 candidate có nhãn/cảnh gồm128 native của hai scorer và73 OOC chung; feature scorer vẫn được tính trong context đầy đủ577 candidate. Chỉ số “valid-only OOC” loại cả hai tập native và chỉ xét cặp đều hợp lệ, khác chất lượng oracle.
- Đã batch dự đoán201 planned trajectories/cảnh ở3 cảnh test (603 candidate forecasts). Chỉ logged trajectory có ảnh tương lai thật: không lấy ảnh của đường đã ghi làm ground truth cho các nhánh giả định. Raw forecasts: candidate_forecasts/.

## 1. Model đọc được gì?

Probe giữ vị trí patch phục hồi gradient không gian hiện tại:

| Feature | MAE Ix/Iy | Mốc dự đoán0 | Giảm lỗi |
|---|---:|---:|---:|
| Tầng3 |0.00999|0.01764|43.4%|
| Tầng12 |0.01609|0.01764|8.8%|

Vậy head không hoàn toàn bất lực với gradient. Feature sớm giữ chi tiết gradient pixel tốt hơn feature cuối trong assay này. Đây là đặc tính low-level pixel; không đồng nghĩa feature cuối mất ngữ nghĩa/vật thể.

Dự đoán It tương lai từ scorer-query feature: RMSE0.20670, mốc “không đổi”0.20644; dấu sáng lên/tối đi đúng khoảng50.1% trên pixel có biến thiên đủ lớn. Chưa hơn mốc đơn giản.

Đã kiểm tra hiện tượng signed-MSE co dự đoán về0 bằng cách tách head độ lớn không âm, dấu và xác suất có biến thiên. Head giữ patch có tín hiệu dấu yếu ở0.5giây (xấp xỉ57–58%), giảm về khoảng51% ở4giây. Head scorer-query vẫn quanh50%. Độ lớn dự đoán cũng chỉ cải thiện ít hoặc kém mốc mean-map tính trên train; không chỉ là lỗi triệt tiêu dấu của MSE. Bảng chi tiết: FACTORED_REPORT.md và individual model metrics.

## 2. Thêm head gradient có sửa được ranking tối ưu không?

Backbone frozen; tất cả dòng là các head train lại cùng dữ liệu, capacity và ranking loss. Chọn checkpoint bằng validation regret, không bằng test. Baseline dưới đây là head đối chứng train lại, không phải checkpoint DrivoR gốc.

| Auxiliary supervision | Valid-only OOC accuracy | OOC accuracy tất cả cặp | Top1 regret ×100 (thấp tốt) |
|---|---:|---:|---:|
| Không gradient |75.04%|81.49%|4.87|
| Gradient thời gian |75.73%|81.89%|4.64|
| Gradient không gian |76.10%|81.95%|4.85|
| Cả hai |76.53%|82.38%|4.69|
| Xáo nhãn gradient thời gian |74.21%|80.82%|5.17|

Temporal-only tăng0.69điểm% valid-only quality; spatial-only tăng1.06điểm%; kết hợp tăng1.49điểm%. Temporal chưa vượt spatial control. Kết hợp tốt hơn riêng từng loại nhưng chưa đạt ngưỡng+2điểm% đã đặt. CI log-bootstrap và per-scene scores ở metrics.json; chỉ3 log test nên không diễn giải như chứng minh phổ quát.

Cấp trực tiếp tín hiệu đo từ hai ảnh quá khứ bằng Sobel, temporal difference và backward Farneback flow (không ảnh tương lai): valid-only quality baseline74.78%, thêm It75.03%, thêm flow74.55%, thêm toàn bộ cue71.93%. Vì vậy không có bằng chứng rằng chỉ cần cấp raw gradient/flow là giải quyết phần ranking tối ưu. CV_RANK_REPORT.md có controls cùng corridor coverage, sai vị trí và sai cảnh.

## 3. Target gradient đang tập trung vào đâu?

Trên155 cửa sổ test:

- It-RMS tương quan với mức ego rẽ: Spearman0.702; với tốc độ ego:0.456.
- It-RMS tương quan yếu với lỗi ranking quality của scorer gốc:0.118 (35 cảnh đủ cặp); với top1 regret:0.022 (39 cảnh).
- ROI vật thể đang di chuyển gần (<30m, speed>0.5m/s, amodal GT boxes) chiếm2.70% diện tích,3.82% năng lượng It. Không được coi toàn bộ phần ngoài ROI là không quan trọng; số liệu chỉ cho thấy loss toàn ảnh dành phần lớn trọng số cho tín hiệu khác ROI này.
- Thành phần offset sáng/tối chung toàn camera chỉ chiếm khoảng5.81% năng lượng; không đủ cơ sở quy tất cả cho exposure.

Đây là tương quan mô tả, không phải xác định nguyên nhân. Nhưng nó chỉ ra một vấn đề của objective: biến thiên cường độ toàn ảnh bị ảnh hưởng mạnh bởi chuyển động camera; học tốt objective đó không tự động đồng nghĩa hiểu tương tác vật thể/đường đi tốt hơn.

## Kết luận hiện tại

Có bằng chứng rằng head scorer-feature khó dự đoán chi tiết biến thiên ảnh tương lai; patch features còn tín hiệu tốt hơn trong ngắn hạn. Chưa có bằng chứng mạnh rằng thiếu gradient intensity là nguyên nhân chính khiến scorer phân biệt chưa tối ưu các đường đều hợp lệ. Auxiliary temporal giúp ít; spatial giúp ít nhất tương đương; cấp raw temporal/flow trực tiếp không tạo cải thiện quality rõ.

Đã thử cả backbone frozen và cập nhật vision encoder bằng LoRA; không chứng minh mọi decoder hoặc mô hình video đều không thể dự đoán. Cần phân biệt thiếu thông tin, khả năng đọc thông tin và mức liên quan của objective với driving quality.

## Cập nhật encoder và xác nhận độc lập đã hoàn tất

LoRA:6 điều kiện ×3 seed, cùng warm-start ranking head; tối đa400 bước, early stop theo validation regret và cho phép chọn checkpoint ban đầu. Trên test cũ: đối chứng74.92%, temporal75.33%, spatial75.68%, both74.93%. Phần lớn checkpoint tốt nhất nằm ngay ban đầu hoặc sau bước đầu; tiếp tục tối ưu thường làm validation xấu đi trong ngân sách này. Vì vậy không diễn giải kết quả nhỏ này thành encoder đã học mạnh năng lực dự báo mới.

Đã hoàn tất xác nhận trên103 cảnh thuộc14 log độc lập.96 cảnh có cặp OOC đều hợp lệ và khác quality;103 cảnh dùng cho top1 regret. Dừng fit LoRA12:55UTC, mở outcomes13:05UTC, không fit lại theo kết quả. Mỗi dòng dưới đây là trung bình3 seed; không dùng ensemble.

| Can thiệp | Backbone frozen: valid-only OOC | Encoder LoRA: valid-only OOC |
|---|---:|---:|
| Không gradient |72.42%|71.89%|
| Temporal |72.70%|72.20%|
| Spatial |72.15%|72.45%|
| Cả hai |72.89%|71.89%|

Frozen temporal tăng0.28điểm%, CI95%[-0.12,+0.71]; both tăng0.47điểm%, CI[-0.16,+1.18]. LoRA temporal tăng0.316điểm%, CI[+0.175,+0.438]; spatial tăng0.561điểm%, CI[+0.223,+0.912]. CI dùng bootstrap4000 toàn log, lấy trung bình seed trên mỗi cảnh trước. Các khoảng này phản ánh biến thiên log của3 seed cố định; không bao gồm mọi nguồn bất định huấn luyện.

LoRA temporal có lợi ích nhỏ lặp lại trên cohort mới, nhưng spatial cũng cải thiện và lớn hơn về point estimate. Không đạt mức cải thiện quality+2điểm% đặt trước. LoRA temporal top1 regret0.1299 so với đối chứng0.1373; chênh lệch−0.00739, CI[-0.01958,+0.00209], chưa xác nhận cải thiện chọn đường tốt nhất. Frozen temporal regret0.1488 so với đối chứng0.1442, cũng không cho lợi ích ổn định. Lưu ý accuracy so cặp và chất lượng đường top1 là hai chỉ số khác nhau.

Kiểm tra precision của cả18 checkpoint LoRA trên validation tái tạo đúng predictions đã lưu (max error0). Chi tiết: CONFIRMATION.json/CONFIRMATION_PAIRED.json cho frozen, lora/CONFIRMATION.md và lora/CONFIRMATION_PAIRED.json cho cập nhật encoder. CONFIRMATION.md frozen trình bày ensemble3; bảng trong tài liệu này dùng trung bình3 run để so cùng cách với LoRA.

**Kết luận sau xác nhận độc lập:** scorer-feature khó dự đoán biến thiên ảnh dài hạn. Supervision temporal có thể giúp ranking một lượng nhỏ, nhưng chưa hỗ trợ kết luận đây là nguyên nhân chính của lỗi phân biệt trajectory tối ưu. Spatial cũng hữu ích; raw intensity target liên quan mạnh tới ego/camera motion. Hướng cơ chế cần phân biệt tiếp là chuyển động/tương tác vật thể quanh corridor và cách chuyển chúng thành lợi ích driving, thay vì chỉ dự đoán biến thiên pixel toàn ảnh.

## Audit

Các run pooled/aux pilot ban đầu dùng proposal context sinh ở anchor muộn hơn cho cửa sổ lịch sử, gây rò thông tin gián tiếp. Đã cách ly tất cả vào quarantine/ và chạy lại toàn bộ với phase verified: native64 sinh lại độc lập từ memory ảnh hiện tại + ego đúng thời điểm, rồi mới append planned trajectory. Dense patch và direct-CV không dùng query context đó. CONTEXT_AUDIT.json lưu chi tiết.

Synthetic numerical checks (Sobel ramp, ảnh hằng, temporal difference), shape/backprop và batch201-query đã pass. Non-critical patch study trước đó không bị ảnh hưởng.
