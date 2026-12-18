# Nhãn tương tác nhiều patch và thử nghiệm CNN+MLP

Đã hoàn tất gán nhãn211.236 cấu hình trên300cảnh/100log; phân tích tương tác thuần bậc3–5 và chạy21lượt mô hình (3seed). Ví dụ cặp A–B trước đây không đại diện đầy đủ cho phần này.

## Độ phủ chính xác

Mọi cảnh có đủ243tổ hợp ba mức của năm patch.48cảnh có đủ3.125tổ hợp năm mức. Các grid này đóng với phép giữ nguyên một tập con patch, nên mọi đối chiếu với tập con đều dùng cấu hình đã đo thật.112dòng OA bổ sung/cảnh không luôn có đủ tập con đo được, nên không dùng chúng để bịa nhãn tương tác đầy đủ.

| Số patch thay đổi | Cấu hình được gán nhãn |
|---|---:|
| 1 | 3,480 |
| 2 | 17,760 |
| 3 | 50,880 |
| 4 | 81,600 |
| 5 | 57,216 |

Có thêm300cấu hình identity. Cấu hình không phải mẫu độc lập: dataset chỉ có100log. Train gồm30log/90cảnh, trong đó83cảnh có chỉ tiêu quality; validation20log/60cảnh,52cảnh có quality. Đây là giới hạn thực tế khi học CNN từ đầu, dù số label rất lớn.

## Nhãn nào đã có?

Mỗi cấu hình lưu sáu target: Δquality, Δquality so với score-additive null, Δquality so với pair-only-score null, Δnative, Δregret và Δinvalid. Target thiếu được mask; không bịa accuracy cho cảnh không có cặp hợp lệ chất lượng khác nhau.

1. **Lợi/hại/trung tính đối với quyết định**: Δaccuracy≥+0,5pp,≤−0,5pp, hoặc giữa hai mức này.
2. **Tương tác vượt tác động riêng lẻ**: đối chiếu score thực với s0+Σ(si−s0), rồi tính accuracy của cả hai bằng cùng GT.
3. **Tương tác vượt mọi thành phần cặp**: thêm đủ residual cặp vào score-additive null; phần chênh còn lại chứa tương tác bậc≥3.
4. **Đủ cả nhóm mới đạt lợi ích**: cấu hình đầy đủ tốt hơn mọi tập con tại cùng các mức can thiệp ít nhất0,5pp; kiểm tra đủ2^k tập con.
5. **Tương tác thuần bậck**: phân rã anchored Möbius trực tiếp trên vector score, loại riêng thành phần của đúng tậpkpatch, sau đó tính chênh accuracy. Điều này khác với chỉ cókpatch đang thay đổi.
6. **Guard oracle**: không tăng regret, native accuracy giảm không quá1pp nếu đo được, không tăng lựa chọn không hợp lệ. Guard dùng để định nghĩa label khám phá; CNN không được nhận GT này ở runtime.

Möbius kiểm tra được trên hàm tổng hợp có tương tác thuần bậc3 biết trước. Có kiểm tra identity, tập con và controlCNN cộng tác động. Các nhãn mô tả functionalinteraction trên grid ảnh nhân tạo, chưa phải nhãn vật thể/ngữ nghĩa độc lập.

## Tương tác bậc3–5 thực sự có ích không?

Bảng dưới đòi hỏi đồng thời: cấu hình thực tăng quality≥0,5pp, qua guard và thành phần thuần bậck đóng góp ít nhất0,5pp so với bỏ riêng nó khỏi vector score. Một cảnh có thể có nhiều cấu hình thỏa; số cảnh giữa các bậc cũng có thể chồng lấp.

| Bậc tương tác thuần | Cảnh train có ít nhất1cấu hình | Log train tương ứng | Cảnh validation | Log validation |
|---|---:|---:|---:|---:|
| 3 | 30 | 20 | 22 | 16 |
| 4 | 16 | 13 | 13 | 10 |
| 5 | 10 | 8 | 6 | 6 |

Có tương tác bậc4 và5, nên phân tích chỉ cặp sẽ bỏ sót một phần. Đồng thời các trường hợp thuần bậc cao có ích ít phổ biến hơn bậc3; không có bằng chứng rằng mặc định phải tăng độ phức tạp tối đa cho mọi cảnh. Đây là thống kê tồn tại sau khi tìm kiếm toàn grid, không phải tỉ lệ cải thiện của một thuật toán chưa biết GT.

## Minh họa đủ3/4/5patch, không chỉ A–B

Các ví dụ chọn từ train, mỗi bậc dùng một log khác nhau; có chủ ý chọn cấu hình đẹp để giải thích nên không dùng như gain trung bình. Bitmask1 áp mức can thiệp đã ghi, bitmask0 giữ ảnh gốc; mọi tập con đều được đo.

| Nhóm | ProfileF1..F5 | Gain đầy đủ(pp) | Hơn tập con tốt nhất(pp) | Đóng góp thuần bậck(pp) |
|---|---|---:|---:|---:|
| 3patch | [-1.0, 1.0, -1.0, 0.0, 0.0] | 19.986 | 2.736 | 0.758 |
| 4patch | [-1.0, -1.0, 1.0, 1.0, 0.0] | 15.127 | 2.096 | 0.655 |
| 5patch | [-1.0, -1.0, 1.0, -1.0, 1.0] | 13.534 | 0.975 | 0.549 |

Ví dụ5patch: blurF1,F2,F4 và sharpenF3,F5 giúp tăng13,53pp trên cảnh train này, hơn tập con tốt nhất0,97pp. Nếu loại riêng thành phần tương tác thuần bậc5 khỏi score, accuracy giảm0,55pp. Cả gain13,53pp không được quy hết cho thành phần bậc5.

![Đủ32tập con của5patch](../../runs/cv_deep_20261209/multipatch_learning_20261213/figures/all_subsets_5patch.png)

![Đủ16tập con của4patch](../../runs/cv_deep_20261209/multipatch_learning_20261213/figures/all_subsets_4patch.png)

![Đủ8tập con của3patch](../../runs/cv_deep_20261209/multipatch_learning_20261213/figures/all_subsets_3patch.png)

## CNN+MLP đã thử như thế nào?

Ảnh đầu vào là ảnh hiện tại: năm cropRGB56×56, ngữ cảnh112×112 quanh chúng thu về56×56, thumbnail cả4camera56×96, tọa độ/camera và ego. Mức can thiệp được đưa vào MLP. Không đưa oracle, targetlabel hoặc ảnh tương lai vào input.

CNN dùng chung trọng số cho năm patch. Bản joint pool thông tin của toàn bộ năm patch rồi đưa vào MLP; khi đổi thứ tự patch,geometry vàmức can thiệp cùng nhau, output giữ nguyên. Nó có khả năng biểu diễn tương tác nhiều patch, không chỉ một cặp. Output của identity luôn bằng0 theo kiến trúc.

Các đối chứng: MLP chỉ mức can thiệp; MLP geometry/ego; CNN cộng riêng tác động từng patch; CNN+MLP joint. Lượt đầu4kiến trúc×3seed,40epoch. Checkpoint chọn trên validationMSE. Bản hồi quy đầu hầu hết dự đoán/ưu tiên giữ nguyên ảnh và không tạo gain. Không coi việc này là bằng chứng CNN không thể học tương tác.

Lượt followup3kiến trúc×3seed,40epoch thêm rankingloss giữa cấu hình tốt/xấu trong cùng cảnh, tăng trọng số quality và chọn checkpoint bằng qualityvalidation có guard. Nó đồng thời thay đổi loss, cách chọn checkpoint và ngưỡngguard: đây là thử nghiệm khám phá, chưa tách riêng nhân quả của từng thay đổi.

Benchmark selector dùng cùng243cấu hình ternary ở mọi cảnh để tránh cảnh dense có lợi thế ngân sách. Huấn luyện cân bằng cảnh và số patch thay đổi; không cân theo số cấu hình để3000profile của một ảnh không lấn át ảnh khác.

| Followup, ensemble3seed | Gain train(pp) | Validation(pp) | Test hồi cứu(pp) |
|---|---:|---:|---:|
| dose_mlp | 0.386 | -0.722 | -0.224 |
| additive_cnn | 2.566 | 0.034 | -0.665 |
| joint_cnn_mlp | 3.090 | 0.079 | -0.287 |

JointCNN tăng3.090pp ởtrain, nhưng validationchỉ0.079pp. Testhồi cứu-0.287pp, CI95%[-1.212;0.631]. Vì CI đi qua0 và regret/invalid có dấu hiệu tăng, chưa có bằng chứng gain tổng quát của CNN mới.

Gain trêntrain trong khi logkhác không có gain là dấu hiệu tổng quát hóa yếu. Số ảnh/logtrain nhỏ so với số cấu hình; mô hình có thể học điều chỉnh trên cảnh đã thấy nhưng chưa dự đoán được interaction có ích ở cảnh mới. Chưa tách được thiếu dữ liệu, thiếu biểu diễn tiền huấn luyện, thiếu tín hiệu phản ứng scorer hay giới hạn kiến trúc là nguyên nhân chính. Không được suy diễn một nguyên nhân duy nhất từ loạt này.

Bản HGB dùng phản ứng scorer của nghiên cứu gốc vẫn có gain2,07pp ở test, nhưng khác input/ngân sách355profile, nên không coi đây là phép ablation sạch chỉ thayCNNbằngHGB.

## Pattern và ý nghĩa cho hướngA

- Tương tác3–5patch có ích tồn tại và đã có label cụ thể để học; không chỉ minh họa cặp.
- Cần tách“cả nhóm có lợi”,“thành phần bậccao có lợi”và“chọn được nhóm đó trên logmới”. Hai việc đầu đã có bằng chứng; việc cuối chưa được CNN mới giải quyết.
- Phần bậccao có thể giúp hoặc cản nhau. Một cấu hình có thành phần bậc5 tốt vẫn có thể có tổng thành phần bậc3/4 gây hại; không gộp mọi residual thành một câu“tương tác tốt”.
- A nên dự đoán cảgainvàrủiro, có fallback và biểu diễn cảnh/patch đủ tốt; chỉ tăng độ phức tạp network chưa tạo được generalization.
- Bước hợp lý tiếp theo là đối chiếu biểu diễn tiền huấn luyện của scorer và tín hiệu probe vớiCNNscratch trên cùng ngân sách/cùnglabel, đồng thời tăng số logtrain thật; không chỉ tăng số cấu hình của cùng ảnh.

## Đủ cho paper chưa?

**Đủ độ phủ tổ hợp cho phân tích giới hạn trong5patch và các mức đã chọn**, có đối chứng score-additive/pair-only/pure-order, rawlabels, nhiều log và các mô hình nền. Có thể viết phần phương pháp gán nhãn và phân tích cơ chế với phạm vi nêu rõ.

**Chưa đủ để kết luận một thuật toánCNN+MLP mới cải thiện policy một cách tổng quát.** Test cũ đã được dùng trong quá trình nghiên cứu nên số CNN ở đây là hồi cứu; cần log độc lập mới cho khẳng định mới. Cần kiểm định candidate generator/scorer khác và dữ liệu rộng hơn nếu muốn claim vượt ngoàiDrivoR/5ROI. Cần đối chứng cùng ngân sách và xác minh split huấn luyện checkpoint nguồn. Kết quả hiện tại là ranking/rawPDMS, chưa phải closedloop.

Các hạn chế này không được thay bằng câu“đã chạy rất nhiều cấu hình”: số cấu hình không phải số scenario độc lập.

## Artifact tái lập

Thư mục: `runs/cv_deep_20261209/multipatch_learning_20261213/`.

- `PROTOCOL.json`: định nghĩa nhãn, split và thiết kếCNN; `LABEL_SELFCHECK.json`, `CNN_SELFCHECK.json`: kiểm tra tính đúng.
- `labels/*.npz`: profiles, sáutarget, nhãn dấu, Möbiusquality, tính cần thiết và guard.
- `pure_order/*.npz`, `pure_order/RESULTS.json`: component thuần bậck và chênhaccuracy khi bỏcomponent đó.
- `inputs/*.npz`: crop/context/globalcamera/geometry/ego hiện tại.
- `models/`, `MODEL_SELECTION_DONE.json`, `predictions/`, `CNN_RESULTS.json`: lượt hồi quy,hashcheckpoint,thời điểm chọn mô hình và kết quả.
- `rank_followup/PROTOCOL.json`, `SELECTION_FROZEN.json`, `RESULTS.json`: followup ranking, giữ rõ đây là exploratory.
- `MULTIPATCH_EXAMPLES.json`, `figures/`: mọi tập con của ví dụ minh họa.

Nhãn gán với ngưỡng0,5pp để định nghĩa hiện tượng, không phải bộ test mới có kiểm soát multiplicity cho mọi pattern. Không đổi primary của nghiên cứu gốc.
