# Novelty của insight và phần phương pháp cần phát triển

**Ngày rà soát:** 14/12/2026, giờ Việt Nam. Đọc sau [bản giải thích theo 8 mục](CV_AD_RESEARCH_EXPLAINED_VI.md).

Đây là rà soát có trọng tâm từ nguồn gốc bài báo và kết quả dự án, chưa phải systematic review hay xác nhận rằng một ý tưởng chắc chắn chưa ai làm. Các công trình arXiv 2026 dưới đây được xem là preprint theo nguồn đã đọc, không mặc nhiên coi là kết quả đã được phản biện.

## 1. Đánh giá hiện tại

**Novelty mà dự án theo đuổi là một phát hiện: các kỹ thuật CV cơ bản có thể điều chỉnh cách mô hình sử dụng tín hiệu thị giác, từ đó cải thiện độ chính xác của quyết định dù giữ nguyên trọng số mô hình.** Blur/sharpen là công cụ được lựa chọn để kiểm chứng phát hiện này, không phải claim về một operator mới.

Cần đánh giá hai việc riêng: phát hiện này mới đến đâu và đã được kiểm chứng đến đâu; sau đó mới đánh giá thuật toán A khai thác phát hiện có thêm điểm mới về phương pháp hay không. Một scientific contribution dựa trên insight không bắt buộc phải chờ một kiến trúc mới hoặc A hoàn chỉnh.

Những phát hiện có giá trị hiện tại gồm: oracle cải thiện ranking bằng can thiệp ảnh; có hiệu ứng tổ hợp; nhiều cấu hình cùng gần tối ưu; metric khớp nhãn không đồng nhất với gain scoring; và mask cố định là baseline mạnh.

Các phép lọc và họ mô hình hiện có là phương tiện thực nghiệm hợp lệ. Đối chiếu chúng với prior art nhằm xác định baseline và tránh nhận nhầm novelty cho công cụ; không thay thế việc đánh giá novelty của insight trung tâm.

## 2. Các công trình liên quan trực tiếp

| Công trình, nguồn gốc | Nội dung giao với dự án | Hệ quả khi viết novelty |
|---|---|---|
| [Meaningful Perturbation, ICCV 2017](https://openaccess.thecvf.com/content_ICCV_2017/papers/Fong_Interpretable_Explanations_of_ICCV_2017_paper.pdf) | Dùng perturbation/mask, trong đó có blur, để giải thích phản ứng của mô hình; thảo luận artifact khi tối ưu mask. | “Blur một vùng rồi đo thay đổi score để tìm vùng ảnh quan trọng” không phải ý tưởng mới tự thân. |
| [PixelRL, bản 2018](https://arxiv.org/abs/1811.04323) và [bản mở rộng 2019](https://arxiv.org/html/1912.07190v1) | Học action xử lý ảnh ở từng pixel; có Gaussian filtering, do-nothing và học xét ảnh hưởng láng giềng. | Cần đối chiếu trực tiếp khi đề xuất action map cục bộ có origin và tương tác. Khác pixel thành patch chưa đủ tạo novelty. |
| [Classification Driven Dynamic Image Enhancement, 2018](https://arxiv.org/abs/1710.07558) | Học enhancement để phục vụ classification thay vì chỉ làm ảnh đẹp với người. | “Chỉnh ảnh để cải thiện tác vụ phía sau” đã có tiền lệ. |
| [Image-Adaptive YOLO, AAAI 2022](https://arxiv.org/abs/2112.08088) | CNN dự đoán tham số xử lý ảnh, học cùng detector theo mục tiêu detection. | Dự đoán tham số CV theo ảnh và tối ưu bằng tác vụ không đủ là điểm mới độc lập. |
| [RawVLA, 2026](https://arxiv.org/html/2609.37530v1) | Neural ISP trước VLA giữ nguyên trọng số; học bằng action loss. Thiết lập chính không yêu cầu giám sát tái dựng RGB từng pixel. | “Frozen policy + bộ xử lý ảnh học được”, kể cả không dùng pixel reconstruction loss, đã có công trình rất gần. |
| [SmokeVLA, 2026](https://arxiv.org/html/2612.10315v1) | Phản hồi độ nhạy theo hướng và attribution không gian từ VLA giữ nguyên trọng số; dùng clean-reference supervision và action consistency cho refinement. | Phản hồi policy theo vùng ảnh và visual correction gắn với hành vi không còn là một claim rộng mới. |
| [TaskIR, 2026](https://arxiv.org/abs/2609.31170) | Restoration thích ứng và refinement dựa trên phản hồi tác vụ. | Cần phân biệt tối ưu tương tác can thiệp cho quyết định với restoration có task feedback. |
| [Dense CRF, NeurIPS 2011](https://papers.nips.cc/paper_files/paper/2011/hash/beda24c1e1b46055dff2c39c98fd6fc1-Abstract.html) | Structured labeling với quan hệ pairwise giữa pixel/vùng ảnh. | Thêm graph hoặc unary/pairwise energy vào classifier chưa tự thành đóng góp phương pháp mới. |
| [Smart “Predict, then Optimize”](https://arxiv.org/abs/1710.08005) | Thiết kế việc học theo lỗi quyết định downstream thay vì chỉ lỗi dự đoán. | Chuyển từ khớp nhãn sang task utility là hướng hợp lý, nhưng nguyên lý chung đã có. Không được bê nguyên bảo đảm của SPO sang bài toán này. |
| [Designing Versatile Samples for Learned Trajectory Scoring, 2026](https://arxiv.org/abs/2609.01799) | Thiết kế trajectory samples giàu thông tin để huấn luyện scorer khi planner được giữ nguyên. | Scorer kém có thể còn do phân bố trajectory supervision. Không quy toàn bộ nguyên nhân cho tín hiệu ảnh khi chưa có đối chứng. |
| [P2-TTA, 2026](https://arxiv.org/abs/2611.30739) | Thích ứng perception/planning, có objective planning và cơ chế kiểm tra update; có cập nhật tham số. | Cần phân biệt preprocessing với parameter adaptation và so chi phí/điều kiện thông tin. |
| [Benchmarking Image Perturbations for Testing ADAS, ICST 2025](https://arxiv.org/abs/2501.12269) | Rà soát và kiểm thử perturbation ở cấp thành phần lẫn hệ thống. | Chỉ tăng số loại perturbation hoặc số phép thử chưa đủ chứng minh một câu hỏi khoa học mới. |

Các mô tả trên chỉ tóm tắt phạm vi cần so sánh; không khẳng định các bài đã giải quyết đúng bài toán trajectory scoring của dự án.

## 3. Định vị đề tài nên cụ thể đến đâu?

### Insight trung tâm

> Các can thiệp CV cơ bản có thể giúp mô hình sử dụng tín hiệu thị giác theo cách tạo ra quyết định chính xác hơn. Ảnh phù hợp hơn cho quyết định không nhất thiết là ảnh rõ hơn ở mọi vùng.

Đây là claim về quan hệ giữa biểu diễn thị giác và quyết định, không phải claim về chất lượng ảnh đối với người quan sát hay một kỹ thuật enhancement mới. Cần đối chiếu trực tiếp với task-driven enhancement và embodied visual processing để xác định phần phát hiện nào đã được biết và phần nào dự án bổ sung được.

### Cụ thể hóa claim để kiểm chứng và đối chiếu

> Học các can thiệp blur/sharpen thưa, có tương tác, trên ảnh camera RGB hiện tại để cải thiện việc so sánh trajectory của một scorer giữ nguyên trọng số; học từ chất lượng của nhiều cấu hình can thiệp thay vì một ảnh sạch đích hay một action map duy nhất; kiểm tra lợi ích vượt mask cố định và vượt chọn patch độc lập trong cùng ngân sách.

Đây là **candidate positioning**, chưa phải tuyên bố “đầu tiên”. Những khác biệt có thể tạo thành một đóng góp nếu phương pháp và thực nghiệm chứng minh được chúng; từng khác biệt riêng lẻ chưa đủ.

Các yếu tố **trajectory ranking**, **chất lượng cả cấu hình**, **nhãn đa trị** và **tương tác có thể kiểm tra** giúp làm rõ phát hiện trung tâm. Chúng không phải danh sách module bắt buộc để đề tài được coi là mới. Chi phí inference trở nên quan trọng khi chuyển sang thuật toán A triển khai được.

## 4. Dữ liệu hiện tại cho phép claim nào?

| Claim | Trạng thái | Bằng chứng còn cần |
|---|---|---|
| Có cấu hình CV làm ranking tốt hơn khi giữ nguyên scorer | Đã có bằng chứng trong thiết lập đã thử | Kiểm tra chuyển scorer/bank và holdout |
| Phối hợp patch có thể tạo hiệu ứng khác tổng từng patch | Có bằng chứng ở một số cấu hình | Kiểm soát năng lượng, tái tối ưu tập con, kiểm tra trên cảnh mới |
| Phân loại trực tiếp mức chỉnh đáng thử | Được hỗ trợ bởi đối chứng ghép cặp | Chạy nhiều seed, giữ ngân sách và input nhất quán |
| A chọn theo nội dung ảnh tốt hơn mask cố định | Chưa được chứng minh; là claim mạnh hơn về khai thác insight | Baseline static mạnh và kiểm định ghép cặp trên holdout mới |
| Ranking tăng kéo theo PDMS/closed-loop tăng | Chưa được chứng minh | Báo metric trajectory được chọn và rollout phù hợp |
| Đã có một phương pháp interaction-aware mới | Chưa | Thuật toán cụ thể, khác biệt với prior art, ablation và validation |

Ví dụ quan trọng: classifier 5 mức XGBoost tốt hơn đối chứng 3 lớp + Ridge khoảng **0,99 điểm %**, CI95% **[0,17; 1,95]**. Nhưng Extra Trees 5 mức vẫn chưa hơn đối chứng tọa độ: **−0,07 điểm %**, CI95% **[−0,50; 0,34]**. Không gộp hai kết quả thành claim “adaptive CV đã giải quyết được scoring”.

## 5. Phương pháp ứng viên nên xây dựng thế nào?

### 5.1. Giữ bài toán hình thức rõ ràng

Gọi `I` là 4 ảnh hiện tại và `a = (a₁,…,aₙ)` là vector can thiệp cho toàn bộ patch. Mỗi `aᵢ` thuộc các mức blur/origin/sharpen. `T(I,a)` là ảnh sau can thiệp. `Q(I,a)` là chất lượng quyết định đo qua scorer và evaluator trên một trajectory bank xác định.

Mục tiêu không chỉ là khớp `a*`, mà là chọn action có lợi ích `Q(I,a) − Q(I,origin)` cao với chi phí chấp nhận được.

Vì teacher còn phụ thuộc ego state và trajectory bank, ký hiệu đầy đủ của nhãn thực ra có thể là `Q(I,s,B,a)`. Nếu A chỉ nhận ảnh, cần kiểm tra độ bất định do không nhận `s,B`. Thử input bổ sung là một ablation chẩn đoán; nếu đưa chúng vào phương pháp cuối phải công bố rõ bài toán đã thay đổi, không âm thầm gọi là image-only.

### 5.2. Học mô hình lợi ích có cấu trúc

Một dạng dễ kiểm tra:

```text
predicted_gain(I,a)
  = Σᵢ unaryᵢ(I,aᵢ)
    + Σᵢⱼ interactionᵢⱼ(I,aᵢ,aⱼ)
    − λ · intervention_cost(I,a)
```

Các thành phần unary cho biết lợi ích riêng; interaction cho biết hai can thiệp bổ trợ hay cản trở; cost kiểm soát diện tích, số patch, mức thay đổi pixel hoặc latency.

Đây là khuôn thiết kế, không phải công thức mới đã được chứng minh. Pairwise model có thể bỏ sót tương tác bậc cao. Phải đo residual và so với mô hình mạnh hơn nếu giả thiết pairwise không phù hợp.

### 5.3. Học từ các cấu hình đã đo

Đề xuất kiểm tra ba cách học trong cùng dữ liệu và ngân sách:

1. **Bắt chước nhãn:** classifier patch 5 mức hiện có.
2. **Set-valued supervision:** công nhận nhiều cấu hình đầy đủ gần tốt, không trộn nhãn độc lập tạo một tổ hợp chưa đo.
3. **Configuration utility/ranking:** học thứ tự hoặc gain giữa các cấu hình trong cùng cảnh, có baseline origin và chi phí can thiệp.

Khi sampling cấu hình, cần kiểm soát việc một số cảnh có teacher budget lớn hơn. Tách theo session và cân bằng theo cảnh; không để một cảnh nhiều cấu hình chi phối toàn bộ loss. So cả trên phần ngân sách chung giữa các cảnh.

Thành phần có thể trở thành methodological novelty phải là **cơ chế cụ thể để học/chọn cấu hình có lợi dù nhãn đa trị và tác động tương tác**, chứ không chỉ đổi cross-entropy thành một ranking loss quen thuộc.

### 5.4. Dùng thị giác thực sự để xây quan hệ

Node có thể lấy từ feature patch hoặc vùng semantic; edge có thể mô tả khoảng cách, quan hệ đối tượng–đường đi, cùng ranh giới, tương ứng giữa camera, hoặc liên hệ theo thời gian nếu có video.

Quan hệ semantic/geometry là điều cần kiểm chứng, không gắn nhãn “decision-critical” chỉ vì một saliency map cho điểm cao. Kiểm tra xem chúng dự đoán tương tác tốt hơn vị trí đơn thuần hay không.

Một decoder tìm action theo predicted utility có thể dùng greedy, beam search hay phương pháp tối ưu khác. Cần tính cả chi phí tìm kiếm và mọi lần gọi scorer. So decoder độc lập và decoder có tương tác dưới cùng ngân sách.

### 5.5. Tính giải thích được phải gắn với kiểm tra

Với một action, phương pháp nên chỉ ra: patch nào được chỉnh, mức nào, cặp nào tạo lợi ích hoặc cản trở dự đoán, và khi nào chọn origin.

Sau đó bỏ một edge/patch hoặc thay mức chỉnh và **đo lại bằng scorer**. Một heatmap đẹp hoặc importance của cây chưa chứng minh cơ chế giải thích là đúng. Nếu không kiểm tra được tương tác dự đoán, cần giới hạn claim interpretability.

## 6. Các thí nghiệm nên ưu tiên

| Ưu tiên | Thí nghiệm | Câu hỏi được giải quyết | Điều kiện quyết định |
|---|---|---|---|
| P0 | Chốt static masks mạnh trên train, kiểm tra adaptive trên development tách nhóm | Có cần thích ứng theo nội dung ảnh? | Không hơn static thì chưa claim adaptive advantage |
| P0 | Matched-energy/count/area controls, random masks và clipping/border controls | Gain đến từ tương tác hay chỉ lượng perturbation/artifact? | Tác động phải còn sau đối chứng phù hợp |
| P0 | Đánh giá độ ổn định nhãn khi đổi ego/trajectory bank có kiểm soát | Image-only target có đủ xác định? | Chẩn đoán thiếu input trước khi tăng model |
| P1 | Unary-only so với unary+pairwise; cùng encoder, teacher rows và search budget | Thành phần tương tác có cần thiết? | Tăng utility trên cảnh mới, không chỉ giảm train loss |
| P1 | Single-label so với whole-set và utility learning | Nhãn đa trị có gây bottleneck? | Gain quyết định, không chỉ exact-label F1 |
| P1 | Feature CV/semantic so với tọa độ; edge thật so với edge ngẫu nhiên | Có đóng góp thị giác vượt prior vị trí? | Cải thiện ghép cặp, có phân tích failure cases |
| P2 | Chốt A rồi đánh giá một lần trên holdout mới và nhiều seed | Hiệu ứng có tổng quát hóa? | Đơn vị thống kê là session, có CI và protocol rõ |
| P2 | Scorer/checkpoint và trajectory bank khác | Có phải artifact riêng một mô hình/bank? | Công bố cả transfer thất bại |
| P3 | Closed-loop và ổn định theo thời gian | Gain có chuyển thành hành vi tốt hơn? | Báo cả metric task, an toàn và latency phù hợp claim |

P0–P1 dùng để phát triển phương pháp; không cần mở holdout cuối trong quá trình đó. Không mặc định lấy một ngưỡng gain tùy ý như “+10%” làm tiêu chuẩn paper. Ngưỡng ý nghĩa thực tiễn và protocol nên chốt trước bước xác nhận.

## 7. Khác biệt cần kiểm tra với các công trình gần nhất

**So với PixelRL:** phải giải thích vì sao mục tiêu trajectory-ranking và dữ liệu cấu hình đòi hỏi cơ chế học/chọn mới, không chỉ đổi reward hoặc kích thước pixel thành patch. Cần baseline local-action policy tương đương về operator set và ngân sách.

**So với RawVLA:** hướng RGB patch control của dự án khác RAW ISP. Nhưng chỉ “giữ nguyên policy” hay “học bằng task loss, không tái dựng ảnh sạch” không đủ phân biệt. Cần chứng minh giá trị của mô hình tương tác và mục tiêu so sánh trajectory.

**So với SmokeVLA:** cần đối chiếu policy sensitivity/spatial feedback, clean-reference dependence và cách đánh giá hành vi. Dự án có thể chọn học từ trajectory utility thay vì hướng về một clean-reference behavior, nhưng thiếu clean reference tự nó chưa là novelty.

**So với task-driven restoration:** phải cho thấy lợi ích khi chủ động giảm một số tín hiệu ở ảnh vốn không có corruption đích rõ ràng, và giải thích vì sao đó là decision utility thay vì chỉ image fidelity.

Các baseline từ miền khác có thể cần adapter vào scorer lái xe. Nếu chỉ cài một phiên bản đơn giản hóa, phải nêu rõ phần nào được tái hiện; không báo là nguyên bản đã được so sánh đầy đủ.

## 8. Có thể định hướng paper theo hai nhánh

### Nhánh A — Empirical/diagnostic contribution

Đây là nhánh trực tiếp phục vụ novelty mà dự án theo đuổi: kiểm chứng và giải thích vì sao những can thiệp CV cơ bản có thể cải thiện độ chính xác quyết định của một scorer giữ nguyên trọng số. Sensitivity, tương tác, oracle headroom và các controls là bằng chứng để phát triển insight đó. Cần xác định điều kiện có lợi/tệ đi, phạm vi chuyển mô hình và cơ chế cạnh tranh. Không bắt buộc phải phát minh kiến trúc mới.

### Nhánh B — Methodological contribution

Một thuật toán cụ thể học và chọn can thiệp theo utility có cấu trúc, xử lý nhiều nghiệm tốt, tạo lợi ích vượt static/unary/task-enhancement baselines, tổng quát hóa và có chi phí triển khai được báo rõ.

**Khuyến nghị:** ưu tiên làm vững insight trung tâm bằng investigation có kiểm soát. Phát triển A để khai thác insight là bước tiếp theo hoặc đóng góp bổ sung, không thay thế novelty của phát hiện bằng novelty của kiến trúc. Chỉ thêm graph/CNN/RL khi có giả thuyết cụ thể cần kiểm chứng.

## 9. Cách viết claim ở thời điểm này

**Có thể viết:**

> Chúng tôi khảo sát tác động của can thiệp thị giác cục bộ lên trajectory ranking của một scorer giữ nguyên trọng số, xây dựng dữ liệu cấu hình có đánh giá utility và phân tích các yếu tố gây khoảng cách giữa oracle và policy học được. Các baseline chỉ ra vai trò của nhãn đa trị, mất cân bằng origin và đối chứng mask cố định.

**Chỉ viết sau khi kiểm chứng:**

> Phương pháp interaction-aware được đề xuất vượt các baseline mạnh trong cùng ngân sách trên holdout độc lập, và ablation xác định thành phần học/chọn tương tác là nguyên nhân tạo lợi ích.

Nếu chưa có closed-loop thì không thêm claim “cải thiện chất lượng lái xe nói chung”. Nếu chưa vượt static masks thì không thêm claim “thích ứng theo ảnh là yếu tố tạo gain”.

## 10. Sản phẩm cần có trước khi chốt methodological novelty

- Một mô tả bài toán và inference contract không mập mờ: A nhận gì, có gọi scorer online không, có dùng ego/bank không.
- Một thuật toán có pseudo-code, objective và thành phần mới được chỉ ra cụ thể.
- Một bảng đối chiếu prior art, đặc biệt PixelRL, RawVLA và SmokeVLA; tiếp tục rà soát citation của các bài gần nhất trước khi nộp.
- Baseline mạnh, ablation khớp ngân sách, và phân tích điều kiện thành công/thất bại.
- Holdout được bảo toàn cho xác nhận, nhiều seed và CI theo session.
- Báo utility thật, các trường hợp tệ đi, runtime và giới hạn chuyển metric.
- Mã, cấu hình, dữ liệu/provenance và quy trình tái lập; không coi số hàng tương quan trong dataset là số mẫu độc lập.

Các nguồn liên quan được đặt ngay trong bảng mục 2 và các kết luận bên dưới là đánh giá/đề xuất của bản rà soát, không phải những kết quả mới đã được thực nghiệm xác nhận.
