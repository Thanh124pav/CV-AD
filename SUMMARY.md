# Kết quả nghiên cứu — giải thích dễ hiểu

Cập nhật ngày 11/12/2026. Đây là bản giải thích ý nghĩa các kết quả, bên cạnh [báo cáo tổng hợp số liệu](reports/overview/research_synthesis.md). Các ví dụ A/B bên dưới dùng để minh họa cách hiểu, không phải mô tả một scene cụ thể trong dữ liệu.

## 1. Kết quả quan trọng nhất: chọn đường chấp nhận được tốt hơn chọn đường tối ưu

**Model phân biệt khá tốt giữa một trajectory vi phạm điều kiện hợp lệ và một trajectory hợp lệ. Nhưng khi cả hai trajectory đều hợp lệ, model phân biệt đường tốt với đường tốt hơn còn yếu.**

Có thể hình dung hai bài toán:

- **Bài dễ hơn:** A có vi phạm, B không có vi phạm. Chẳng hạn A rời khỏi vùng được phép chạy, B vẫn đi trong vùng hợp lệ. Scorer cần nhận ra sự khác biệt lớn về tính hợp lệ.
- **Bài khó hơn:** A và B đều không vi phạm, nhưng B có tổng chất lượng tốt hơn — ví dụ tiến lên hiệu quả hơn hoặc có đánh đổi giữa tiến độ, khoảng cách thời gian và độ êm phù hợp hơn theo metric. Scorer phải nhận ra sự khác biệt tinh hơn.

Khi kiểm tra hai checkpoint gốc trên cùng các trajectory ngoài tập native của cả hai:

| Việc cần phân biệt | DrivoR: xếp đúng | GTRS-Aug: xếp đúng | Trung bình hai checkpoint |
|---|---:|---:|---:|
| Một đường fully valid, đường còn lại không fully valid | **98,20%** | **93,34%** | **95,77%** |
| Hai đường đều fully valid, nhưng khác chất lượng | **57,26%** | **58,46%** | **57,86%** |

Fully valid ở đây nghĩa là vượt qua nhóm điều kiện hợp lệ trong oracle metric; nó không có nghĩa “đây là đường tốt nhất”. Tỷ lệ được lấy trung bình theo cảnh, không gộp mọi pair như các mẫu độc lập. Nhóm một valid/một không valid có33cảnh đủ pair; nhóm hai valid có35cảnh, thuộc3log test cũ.

**Ý nghĩa:** vấn đề nổi bật không chỉ là “model không biết đường nào xấu”. Nó còn nằm ở việc **xếp thứ tự chất lượng trong số các đường đã chấp nhận được**. Model có thể tránh lựa chọn rất tệ mà vẫn thường xuyên bỏ lỡ lựa chọn tốt nhất.

Con số **42,14% lỗi** đã trao đổi trước đây chính là phần còn lại của57,86% đúng trong hàng thứ hai. Nó không bao gồm native candidates. Nếu thêm native của cả hai model, lỗi trong nhóm hai đường đều hợp lệ giảm còn **39,34%**, tức đúng khoảng60,66%.

Nguồn số liệu: [cross-scorer JSON](runs/cv_deep_20261209/metrics/cross_scorer_error_rates.json), nhóm `one_fully_valid_other_not` và `both_fully_valid`; [native-inclusive](runs/cv_deep_20261209/NATIVE_INCLUSIVE_ERROR_RATES.md). “Một valid/một không valid” khác với nhóm rộng hơn “khác multiplicative components” có lỗi trung bình4,25%; bảng trên dùng đúng nhóm một valid/một không valid, lỗi4,23%.

## 2. Scorer thực sự nhận gì khi đánh giá một đường đi mới?

Trong các thí nghiệm này, scorer nhận **ảnh hiện tại, trạng thái xe và trajectory dự định** rồi cho điểm trajectory đó. Khi chấm nhiều trajectory trong cùng cảnh, chúng dùng cùng quan sát hiện tại.

Ví dụ: từ cùng một ảnh giao lộ hiện tại, model được hỏi “nếu đi theo A thì sao?” và “nếu đi theo B thì sao?”. Scorer phải suy luận sự phù hợp của A/B từ thông tin đang có. Nó không tự nhận được ảnh tương lai riêng của A và B chỉ vì hai trajectory đã được đưa vào scorer.

Khi xe thực sự chạy và có observation tiếp theo, có thể có ảnh mới để tiếp tục lập kế hoạch. Nhưng trong phép so sánh offline nhiều nhánh hiện tại, chỉ đường thực sự ghi trong log có ảnh tương lai ground truth. Simulator đang dùng không render camera tương lai cho mọi nhánh giả định.

Điều này giúp hiểu bài toán: scorer cần dùng thị giác hiện tại để đánh giá các phương án, trong khi kết quả của chúng chưa được quan sát trực tiếp.

## 3. Proposal 1 cho biết điều gì?

Proposal1 hỏi liệu nhấn mạnh vùng ảnh liên quan đến trajectory có giúp scorer đánh giá tốt hơn không.

**Kết quả quan sát được:** khi làm mờ vùng hành lang đường đi, ranking suy giảm rõ hơn khi làm mờ vùng đối chứng. Nhưng làm sắc nét vùng đó hoặc dùng readout tập trung vào corridor chưa tạo cải thiện ổn định so với các đối chứng phù hợp.

Có thể hiểu như sau: ta che bớt một đoạn đường quan trọng trong ảnh và model trả lời kém đi. Điều đó cho thấy nó đang sử dụng tín hiệu ở đoạn đường đó. Tuy nhiên, chỉ làm đoạn đường rõ hơn chưa đủ giúp nó quyết định đúng rằng “đườngB tốt hơn đườngA”.

**Insight:** model có sử dụng thông tin thị giác liên quan; khâu biến thông tin đó thành so sánh chất lượng trajectory vẫn là nơi cần cải thiện. Kết quả này hỗ trợ câu “model thấy được tín hiệu hữu ích nhưng chưa khai thác tối ưu”, chưa có nghĩa nó đã nhận diện đầy đủ mọi thứ cần thiết.

Số liệu: blur corridor so shifted control làm OOC accuracy giảm **5,66 điểm % DrivoR** và **10,99 điểm % GTRS**. Corridor readout so random có tín hiệu+3,02điểm%, nhưng so global lại−2,72điểm% và mất10,61điểm% native accuracy. Vì vậy chưa đạt điều kiện thành công của phương pháp.

## 4. Proposal 2 cho biết điều gì? Có phải chỉ do output head kém?

Proposal2 thử lấy feature ở các độ sâu khác nhau và xem bỏ bớt phần cuối có giúp ranking không.

**Kết quả chính: cắt lớp cuối chưa giúp; giữ full-depth thường tốt hơn khi head và supervision được kiểm soát.** Không có bằng chứng rằng các lớp cuối đơn giản là phá hủy mọi thông tin thị giác hữu ích.

Một kết quả tưởng mâu thuẫn nhưng thực ra có ý nghĩa:

- Lớp sớm giúp tái tạo màu sắc/gradient pixel dễ hơn.
- Lớp cuối giúp đọc một số thông tin về object, khoảng cách và correspondence tốt hơn.

Ví dụ, hai ảnh cùng một xe có thể khác màu sáng/tối ở từng pixel. Để nhận ra “đây vẫn là cùng một xe”, biểu diễn tốt không cần giữ nguyên mọi pixel. Vì thế tái tạo ảnh kém hơn không tự động đồng nghĩa hiểu cảnh kém hơn.

**Output head có vai trò thật:** với feature cố định, dùng head phi tuyến thay head tuyến tính có thể cải thiện ranking; giữ xử lý decoder cuối cũng giúp. Ví dụ một matched comparison ở DrivoR full-depth cho+7,60điểm% OOC khi dùng Head128 thay linear head.

Nhưng chưa thể kết luận “chỉ thay output head là xong”, vì các cải thiện còn phụ thuộc cách truyền feature, loss và lựa chọn top‑1. Các phép swap/refit head cũng chưa cho lợi ích đồng nhất của matching features. Chạy lâu hơn từ160→480epochs với cùng thiết lập không chọn được checkpoint tốt hơn.

**Insight:** model còn chứa thông tin có thể đọc ra; cách đọc và tổng hợp thông tin có giới hạn. Vấn đề không được định vị hoàn toàn vào một head duy nhất hay một layer duy nhất.

## 5. Model dùng thị giác tốt hơn có chắc chọn đường tốt hơn không?

**Không tự động.** Có ít nhất ba việc khác nhau:

1. Nhận ra tín hiệu: trong ảnh có vật thể gì, hai camera có cùng một vật thể không, vật thể thay đổi vị trí ra sao.
2. Hiểu tín hiệu đó liên quan thế nào đến một trajectory cụ thể.
3. Tổng hợp các lợi ích/rủi ro thành điểm, rồi chọn đường tốt nhất.

Chúng ta đã thấy matching auxiliary cải thiện khả năng ghép cùng vật thể giữa các camera, nhưng ranking không tăng tương ứng một cách ổn định. Trên test cũ, raw cross-view matching tăng khoảng **7,35 điểm %** so plain LoRA, trong khi tương quan scene-level giữa CV gain và OOC gain chỉ khoảng0,10.

Điều đó có nghĩa là “nhìn/ghép object tốt hơn” chưa đủ nếu scorer chưa chuyển phần thông tin thêm đó thành đúng lợi ích của trajectory. Đây là một lý do project cần kiểm tra cả CV task lẫn driving-quality task.

Các kỹ thuật CV đã thực sự chạy gồm **Faster R-CNN object detection, feature matching cross-view/time, SIFT/RANSAC, Farnebäck flow, detector-seeded KLT tracking, object/geometry probes và integrated gradients**.

Tracking có tín hiệu hữu ích nhưng vẫn yếu dần theo thời gian: sau1,5giây, khoảng45,8% detector seeds còn track hợp lệ trên test, IoU trung bình0,415, tốt hơn đối chứng giữ nguyên box0,154. Đây là tracking diagnostic; chưa phải full MOT benchmark.

## 6. Vì sao pair accuracy tăng mà đường được chọn vẫn có thể tệ hơn?

Pair accuracy hỏi: **trong các cặp đường, model xếp đúng bao nhiêu?** Top‑1 quality hỏi: **cuối cùng model chọn đường nào?**

Ví dụ minh họa: một model xếp đúng nhiều cặp ở giữa bảng nhưng nhầm một đường nguy hiểm lên đầu. Pair accuracy có thể khá cao, nhưng xe vẫn chọn nhầm. Một model khác xếp sai thêm vài cặp chất lượng gần nhau nhưng giữ được đường tốt nhất ở đầu có thể hữu ích hơn khi điều khiển xe.

Vì vậy chúng ta đo thêm **regret**: chênh lệch chất lượng giữa đường tốt nhất có trong bank và đường model chọn. Regret càng thấp càng tốt.

Trên103cảnh thuộc14log mới:

- Original DrivoR có OOC accuracy61,74%, regret8,87điểmPDMS.
- Một full-depth learned head có accuracy76,65%, nhưng regret10,60điểm — so cặp tốt hơn, lựa chọn đầu bảng chưa tốt hơn.
- Giảm trọng số risk confidence theo cấu hình chọn từ validation đạt accuracy66,53%, regret6,93điểm. Cách gộp confidence có vai trò riêng, ngoài chất lượng feature.

Tuy nhiên đem risk attenuation vào CEM search chưa làm kết quả driving tốt hơn: original TOAD89,64điểmPDMS, attenuated calibrated89,45điểm. **Sửa được bảng xếp hạng của một candidate bank chưa chắc sửa được hành vi của bộ tìm kiếm.**

Các accuracy ở đoạn này dùng định nghĩa OOC của family xác nhận chính, khác common-OOC trong bảng đầu; chỉ so các dòng cùng phép đánh giá.

## 7. Model có robust với patch không quan trọng không?

**Có ở mức tương đối.** Khi xóa25% patch có attribution thấp, OOC accuracy thay đổi ít: **+0,18 điểm %**. Xóa25% patch có attribution cao làm accuracy giảm **5,19 điểm %**.

Điều này cho thấy model không phụ thuộc đều vào mọi patch. Nó có thể chịu được việc mất một phần thông tin ít ảnh hưởng theo thước đo attribution đang dùng.

Tuy nhiên, “accuracy trung bình gần như không đổi” không có nghĩa từng quyết định đều giữ nguyên. Với low-attribution25%, khoảng3,88% ordering OOC thay đổi, và top‑1 có thể đổi dù các đường sát điểm nhau. Khi xóa50% low-attribution patches, accuracy bắt đầu giảm0,79điểm%.

**Insight:** có dư thừa và khả năng chống nhiễu nhất định, nhưng chưa phải bất biến tuyệt đối với non-critical tokens. Patch ít attribution đối với một pair cũng chưa chắc vô ích cho mọi pair.

## 8. Giả thuyết thiếu temporal intensity gradient được kiểm chứng ra sao?

Giả thuyết đặt ra là: model biết đường nào tương đối ổn nhưng chưa biết đường nào tối ưu vì chưa đọc được hướng/mức thay đổi ảnh theo thời gian.

Đã thêm head dự đoán biến thiên cường độ ảnh theo thời gian/không gian, thử cả frozen encoder và cập nhật encoder bằng LoRA, tách dự đoán độ lớn/dấu, có spatial/shuffled controls. Tổng117run hợp lệ.

**Có một phần tín hiệu thời gian ngắn hạn:** head giữ vị trí patch đoán đúng chiều sáng lên/tối đi khoảng57–58% ở0,5giây, giảm về khoảng51% ở4giây. Feature scorer được gộp lại chỉ quanh50% trong assay dự báo dấu này.

Nhưng điều quan trọng hơn là thêm nhiệm vụ đó có sửa ranking không. Trên14log mới, chất lượng phân biệt hai OOC đều hợp lệ:

| Nhánh | Không thêm gradient | Thêm temporal | Thêm spatial |
|---|---:|---:|---:|
| Encoder frozen |72,42%|72,70%|72,15%|
| Encoder cập nhật LoRA |71,89%|72,20%|72,45%|

Temporal giúp một lượng nhỏ ở nhánh LoRA, khoảng0,32điểm%; spatial cũng giúp và có point estimate lớn hơn. Chưa xác nhận được cải thiện top‑1 chắc chắn.

**Một lý do objective có thể chưa trúng:** biến thiên pixel toàn ảnh bị ảnh hưởng nhiều bởi chính camera/ego đang di chuyển. Mức biến thiên ảnh tương quan0,70 với mức ego rẽ nhưng chỉ0,12 với lỗi quality ranking. Học dự đoán ảnh thay đổi chưa đồng nghĩa học đúng tương tác xe–vật thể cần để chọn đường tốt hơn.

**Insight:** khả năng dự báo temporal pixel dài hạn còn yếu, nhưng chưa có bằng chứng rằng đây là nguyên nhân chính của lỗi optimal-quality ranking. Ta vẫn cần một target bám sát lợi ích/rủi ro của từng đường.

Đã batch dự đoán201trajectory/cảnh cho3cảnh. Các nhánh giả định chưa có camera GT; chỉ logged trajectory có ảnh thật để chấm. Không dùng ảnh tương lai của đường đã ghi làm GT cho tất cả phương án.

## 9. Lặp hoặc khuếch đại late layers có giúp không?

Hai phương án được kiểm tra **riêng**, không gộp; quét layer9–12 của backbone12layer.

### A. Đưa output layer l chạy lại chính layer l

Quality accuracy common-OOC: baseline57,26%; lặp layer9/10/11/12 lần lượt **39,74% / 47,34% / 52,09% / 43,03%**.

Cả bốn đều giảm. Validation chọn layer11 nhưng test vẫn giảm5,17điểm%.

Có thể hiểu block như một phép biến đổi đã được học trong một chuỗi xử lý cụ thể. Dùng nó lần thứ hai trên output của chính nó không bảo đảm tăng khả năng suy luận; có thể làm biểu diễn lệch khỏi đầu vào mà các lớp sau đã quen. Đây là cách giải thích phù hợp với kết quả, chưa phải cơ chế đã được tách riêng bằng đối chứng. Kết quả hiện tại áp dụng **nguyên block frozen**; chưa thử recurrent block được train lại hoặc có gate.

### B. Khuếch đại output ở patch quan trọng

Validation chọn layer9, nhân2 tại25% patch quan trọng. Accuracy **57,26%→57,94%**, nhưng regret xấu hơn **0,0593→0,0780**. Hai random masks cùng diện tích đạt59,62% và59,91%; chưa có lợi ích riêng của việc chọn patch bằng saliency hiện tại.

Có một cơ chế kiến trúc giải thích vì sao vị trí khuếch đại quan trọng:

- Sau layer11, LayerNorm ở lớp tiếp theo gần như xóa tác dụng của việc nhân toàn bộ vector patch với một số dương. Có thể hình dung tăng âm lượng rồi đi qua bộ tự chuẩn hóa âm lượng: mức tăng phần lớn bị kéo trở lại.
- Sau layer12, không còn attention để thay đổi patch truyền sang scene tokens scorer đọc; điểm không đổi.
- Sau layer9–10, còn các bước xử lý để can thiệp ảnh hưởng đến scene tokens, nên điểm thay đổi rõ.

**Insight:** giữ late processing là hữu ích trong các phép thử head/depth, nhưng không có nghĩa cứ lặp hoặc nhân biên độ late features là tốt hơn. Muốn can thiệp hiệu quả phải xét đường truyền thông tin và normalization. “Patch làm quyết định nhạy” cũng chưa chắc là “patch nên được khuếch đại để quyết định đúng”.

Raw outputs đã giữ để sau này tạo label cho regressor chọn layer; chưa train regressor trên test cũ.

## 10. Hiện đã biết lỗi nằm ở đâu đến mức nào?

Có thể mô tả kết quả bằng một chuỗi:

**Ảnh → feature vật thể/chuyển động → tín hiệu liên quan trajectory → các thành phần điểm → tổng điểm → lựa chọn top‑1/CEM.**

Các thí nghiệm đã định vị được một số khâu:

- **Ảnh→feature:** model dùng ảnh và late features vẫn có object/geometry/correspondence cues. Không phù hợp với giải thích “model hoàn toàn mù thị giác”.
- **Feature→đánh giá trajectory:** readout/decoder depth và nonlinear head có ảnh hưởng; tăng chất lượng CV probe chưa chuyển ổn định thành ranking gain.
- **Thành phần→tổng điểm:** risk confidence có thể đảo thứ tự dù các thành phần chất lượng đã đúng trong một số cặp. Reweighting giúp trên bank mới.
- **Tổng điểm→quyết định/search:** pair accuracy và CEM outcomes có thể đi khác hướng. Cần tối ưu cả lựa chọn đầu bảng và phản ứng của search.

**Kết luận dễ nhớ:** model đã có khả năng nhận ra nhiều lựa chọn chấp nhận được, nhưng chưa sử dụng và tổng hợp thông tin đủ tốt để ổn định chọn lựa chọn tốt nhất. Bằng chứng hiện tại ủng hộ tập trung vào quality ordering, trajectory-conditioned evidence và score aggregation; chưa có một nguyên nhân duy nhất giải thích toàn bộ lỗi.

## 11. Những giới hạn cần giữ khi sử dụng kết luận

- Con số trung bình hai scorer chỉ mô tả DrivoR và GTRS-Aug đã chạy; chưa phải mọi architecture/kiểu train. SparseDriveV2 OOC interface còn thiếu, không coi là fail.
- Test cũ có39cảnh/3log, các phân tích mở rộng là development. Một số family đã xác nhận trên103cảnh/14log mới; không lấy việc xác nhận một family thay cho mọi family.
- Oracle là NAVSIM-v2 raw single-stage PDMS, không phải đầy đủ EPDMS hoặc bằng chứng an toàn lái xe thực.
- Các pilot có lỗi oracle/context/motion đã cách ly và không dùng để kết luận. Chi tiết trong báo cáo tổng hợp.
- “Có dùng thông tin”, “probe đọc được thông tin”, “xếp hạng đúng” và “lái tốt hơn” là các kết quả khác nhau; các thí nghiệm đang giúp tách chúng ra.

Các bảng chi tiết, CIs, audit và liên kết tới số liệu gốc: [research_synthesis.md](reports/overview/research_synthesis.md). Mã và dữ liệu numerical đã được lưu trong repo; ảnh, checkpoint và caches lớn vẫn ở máy thí nghiệm theo [hướng dẫn tái lập](reports/overview/reproducibility.md).

## 12. Vòng tiếp tục ngày11/12: có gain trên bank, nhưng đã biết nó đến từ đâu và fail ở đâu

Vòng mới sửa phép khuếch đại trước đó: thay vì nhân output patch rồi bị LayerNorm triệt tiêu, **tăng V của patch sau LayerNorm, trước attention**. Giữ Q/K và trọng số model; nhánh này chạy riêng với recurrence.

Validation chọn layer12, nhân V×1,5 ở25%patch có saliency cao. Trên103cảnh/14log đã dùng trước đó:

- Phân biệt hai OOC đều hợp lệ: **51,21%→54,59%**, tăng3,38điểm%, CI95%[2,69;3,92].
- Regret của lựa chọn tốt nhất trong bank: **8,87→7,87điểmPDMS**.
- Đối chứng patch ngẫu nhiên chỉ đạt52,43/52,63% quality accuracy.

**Nhưng insight không phải “model đã hiểu quality tốt hơn”.** Khi chỉ đổi phần TTC/progress/comfort, accuracy gần như giữ51,22%; chỉ đổi risk confidence đã đạt54,13%. Vì vậy phần lớn gain trong ordering các đường hợp lệ được tái hiện bằng việc thay đổi mức phạt risk giữa chúng. Feature thị giác có thể giúp bằng cách sửa cách tổng hợp confidence, chứ không chỉ bằng việc đọc được thêm một vật thể hay dự báo tương lai tốt hơn.

Đánh đổi là nhóm một valid/một không valid giảm91,29→90,31% accuracy. Với các đường DAC-invalid, predicted DAC confidence trung bình tăng0,283→0,326. Tức là model bớt phạt một số đường hợp lệ nhưng cũng tự tin hơn vào một số đường không hợp lệ.

**CEM làm lộ lỗi hiếm:** PDMS trên103cảnh giảm89,64→88,02 ở bản V gain hiệu chỉnh. Có11cảnh tốt hơn trên1điểmPDMS, nhưng thêm3cảnh có multiplier bằng0 kéo kết quả xuống. Trong một case, vòng1 có67,2%mẫu hợp lệ nhưng elite8 chỉ37,5%hợp lệ; mỗi vòng vẫn có lựa chọn oracle100điểm. Vì vậy fail không phải do generator hết đường tốt: scorer ưu tiên sai, rồi search tiếp tục tập trung vào vùng sai.

Footprint audit chỉ rõ sai lệch: ba case vượt biên drivable khoảng0,38m,0,10m và0,008m. Metric xét góc xe chứ không chỉ đường tâm; một case chỉ vượt khoảng8mm trong1bước cũng bị DAC nhân về0. Cần phân biệt lỗi metric sát biên với mức độ nguy hiểm vật lý, thay vì coi mọi zero-score là cùng một loại.

Sau đó đã thử **giữ risk bảo thủ từ scorer gốc, chỉ dùng quality từ feature mới**. Trên3CEMseeds2/3/5 của103cảnh cũ, biến thể min-risk tăng0,45điểmPDMS nhưng CI vẫn chứa0. Không chọn lại cấu hình theo số này.

Đã kiểm chứng riêng trên **140cảnh/16log chưa dùng**, khóa cấu hình và lưu hash toàn bộ predictions trước mở oracle:

| Phương pháp | PDMS×100 trên log mới |
|---|---:|
| Native anchor |92,42|
| Original TOAD |92,05|
| V gain, cùng cấu hình từ validation |92,90|
| Hybrid min-risk, primary đã khóa |92,43|

Primary chỉ tăng **0,38điểm**, CI95%[−0,09;+1,08], chưa đạt gate+0,5điểm. V gain có point estimate+0,85điểm nhưng CI cũng chứa0; đây là secondary control, không đổi primary để chọn kết quả đẹp hơn. Hybrid min-risk cũng gần bằng native anchor, chưa cho thấy search tìm ra lựa chọn tốt hơn native policy một cách ổn định.

**Cách hiểu dễ nhớ:** tăng tín hiệu patch có thể sửa một phần ordering giữa các đường đã ổn, nhưng cũng có thể làm confidence về điều kiện hợp lệ kém tin cậy hơn ở những vùng search khai thác. Tiến bộ phải được kiểm tra đồng thời ở quality ordering, feasibility, rare tails và lựa chọn sau CEM.

[Báo cáo vòng11/12, CIs và ảnh minh họa](reports/late_layer_followup/late_layer_v_gain_and_cem_audit.md).
