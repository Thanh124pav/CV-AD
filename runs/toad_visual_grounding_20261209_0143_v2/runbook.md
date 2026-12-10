# TOAD — Visual Grounding and Out-of-Candidate Trajectory Ranking: Overnight Research Runbook

**Date:** 2026-12-08  
**Audience:** Autonomous coding/research agent running on one H100 80 GB.  
**Objective:** Complete a meaningful, end-to-end preliminary experimental cycle for both proposals in one overnight session, and actively investigate alternative hypotheses if both fail. This is an execution specification, not a request to stop after writing a plan. The experimental outcomes are unknown.

## 0. Instructions to the executing agent (highest priority within this runbook)

Implement and run the experiments, collect actual measurements, and produce a decision for **each** proposal before the overnight compute budget expires. Reuse the same dataset, candidate bank, oracle scores, and frozen features wherever possible. Do not stop at reproduction or merely generate scripts. The priority is scientific evidence and rapid iteration, not maximizing dataset size or reproducing every number in the original papers. Keep the scope on **ranking generalization and visual mechanisms**, not inference acceleration. The TOAD optimizer and native generator stay fixed for method comparisons. Proposal 1 may use a small trained refiner if needed; Proposal 2 trains lightweight scoring heads on frozen truncated features. Neither requires retraining the full backbone in this run.

If **both proposals fail**, do not stop: use their ideas as inspiration, inspect the actual failures, propose new falsifiable hypotheses about visual grounding or representation depth and trajectory–scene interaction, implement controlled tests, run them, and use the resulting evidence to refine or reject the hypotheses. The fallback protocol in Section IV specifies how. Do not force a positive result or present an exploratory correlation as a verified mechanism. A blocked or inconclusive experiment is not a falsified hypothesis; attempt a feasible substitute and explicitly label what remains untested.

## I. Shared research question and experimental protocol

**Research question:** What limits the ranking generalization of pretrained trajectory scorers beyond their native proposal sets, and can a visual intervention overcome that limitation?

TOAD demonstrates that certain frozen scorers are poor search objectives and hypothesizes that fixed-vocabulary versus dynamically generated training proposals explains the difference. Our two proposals investigate potential *representational mechanisms* behind that observation. The fixed/dynamic comparison is required as a cross-model exploratory control whenever compatible checkpoints are available. It is not a controlled causal experiment unless the training regime alone is varied; full backbone retraining to establish causality is not a requirement for tonight.

### I.1. Shared experimental pipeline

1. Audit the actual repository versions, supported model interfaces, checkpoint loading, data splits and metric evaluator. Run the portable synthetic smoke test, then run on real data. Synthetic results are debugging only.
2. Use GTRS-A and SparseDriveV2 as primary fixed-vocabulary failure cases and DrivoR as the dynamic-proposal positive comparator. Use identical real scenes and candidate pairs where interfaces permit. Do not silently substitute a different checkpoint or planner. If only DrivoR runs, report findings for DrivoR only and mark the fixed/dynamic comparison blocked. DriveTTO is an optional baseline if runnable; do not spend the night recreating unpublished code.
3. Create a single diagnostic bank per scene with native candidates, independent physically plausible control-space perturbations of multiple native proposals, and CEM-generated candidates across generations. Record source planner and seed. For cross-model comparisons use a common bank, and distinguish each model's own native subset from the shared pool. Measure distance to each native set; out-of-candidate is not automatically OOD. Deduplicate trajectories, preserve the same horizon and initial state, and keep candidate feasibility checks separate from oracle ranking.
4. Compute offline NAVSIM metric components and composite oracle scores consistently. If the v2 evaluator needs two-stage continuations for full EPDMS, use the documented single-stage/local metric for candidate ranking and report it under its actual name; do not label it EPDMS. Run the official closed/pseudo-closed-loop metric only when its complete inputs are available. No oracle input to any inference method.
5. Run both original scorers and both interventions on the same candidate bank. Record native-only, new-only and mixed pairwise ranking accuracy, Kendall tau-b, Spearman correlation (when defined), top-1 oracle regret, and distance-bin results. Preserve ties and report eligible pair counts. Aggregate per scene and compute paired scene-bootstrap confidence intervals, rather than treating all pairs as independent. Save raw outputs for both proposals.
6. Run TOAD with the unchanged CEM settings using the best validation-selected variant from each proposal, if ranking and interface evidence justify it. Compare against original TOAD and relevant matched controls with common initial candidates and seeds. Do not claim a full benchmark from a partial split.

### I.2. Data splitting and supervision

- Debug on a small subset first. A synthetic run cannot validate either hypothesis.
- For any fitted head, refiner, calibration, threshold or truncation selection, use permitted training scenes and a separate validation split; keep final evaluation scenes untouched. Use scene/log-disjoint splits, not random trajectory splits within the same scene. If an official training subset is available, prefer it; if using a permitted development split, label results explicitly as development results. Do not train on official warmup/navhard/navtest held-out test scenes or tune using their oracle labels. Where training data cannot be acquired tonight, run diagnosis and training-free variants, and mark trained interventions blocked, not failed.
- Cache offline labels and features only once where possible. Keep split assignments immutable and candidate IDs stable. Use official annotations to identify regions for *diagnosis* only; deployment-style interventions must use legal inference inputs (e.g. pretrained detections, geometry and current observation), not future ground truth.
- Use a fixed, matched head and training procedure across depths in Proposal 2, including a full-depth head trained from scratch with the same supervision. Select all hyperparameters on validation, then evaluate once on the untouched test subset.

### I.3. Overnight execution schedule (one H100; timebox, not a runtime guarantee)

At launch record remaining wall-clock allocation (Slurm time limit) and set an experiment deadline leaving a 15–30 minute buffer to save results. Use these relative budget fractions as a default; adjust to measured throughput and log why. Overlap CPU data preparation / oracle caching with GPU jobs if resources permit, but avoid launching competing GPU jobs without measuring VRAM. Do not wait indefinitely on blocked downloads or missing implementations.

| Phase | Share of usable time | Deliverable |
|---|---:|---|
| A. Setup and smoke test | 15% | Working checkpoint, real-scene evaluator, interface audit, dataset inventory |
| B. Shared candidate bank and baseline | 20% | Cached candidates/oracles, native vs new ranking, initial fixed/dynamic comparison |
| C. Proposal 1 | 20% | Controlled masks, feature probes where feasible, evidence enhancement, matched baselines, held-out results |
| D. Proposal 2 | 25% | Early/mid/late/final probes and trained matched heads, truncation selection, held-out results |
| E. Integration, fallback and report | 20% | TOAD comparison; if both fail, new hypotheses and actual experiments; final report |

Start at 20–50 real scenes for debugging; scale to 100–300 independent scenes for preliminary diagnosis if feasible, with separate training/validation scenes for learned components. Start with a few depths (e.g. 25%, 50%, 75%, final) and a small number of candidates/perturbations per scene, increasing only after throughput is measured. These are resource defaults, not claims of statistical adequacy. If running a complete stage becomes infeasible, reduce scene/candidate count or number of variants while keeping both proposals and matched controls; report actual counts and uncertainty. If training data is available, use short, validation-monitored head training and shared cached activations; save best validation checkpoints. Reserve time for the fallback if early results are negative. An overnight run is an initial research decision, not a guarantee of publication-level evidence or full reproduction.

### I.4. Pass/fail decision contract

Before inspecting held-out outcomes, write the primary metric, expected direction, minimum practically relevant effect and control comparisons to `protocol.md` (or a timestamped config). Suggested preliminary default: +2 percentage points in scene-averaged OOC pairwise accuracy vs the relevant matched baseline, no more than a 1-point native accuracy drop, and an improvement in top-1 regret; justify/adjust these on development data only. Confidence intervals and sample size determine whether a signal is conclusive; the thresholds are pragmatic, not derived from TOAD.

- **Supported / preliminary positive:** mechanism prediction and matched intervention both show the expected direction; report magnitude and uncertainty, and check whether downstream TOAD agrees. A noisy positive is preliminary, not confirmed.
- **Mechanism supported, method failed:** diagnosis supports the hypothesis but the implemented intervention does not improve ranking. Try one controlled method variant if budget permits; keep the distinction.
- **Failed / contradicted in tested setting:** an adequately measured experiment contradicts the predeclared mechanism or shows the matched method is not beneficial (with uncertainty narrow enough to rule out the chosen relevant improvement). Do not equate non-significance with falsification.
- **Inconclusive / blocked:** insufficient data, missing checkpoint/interface, inadequate power, unverified evaluator, or unavailable training split. State the exact blocker and test a feasible alternative, not an invented result.

Evaluate H1/H2/H4 and corresponding Proposal 2 hypotheses separately, including fixed/dynamic predictions; record whether each prediction is supported, contradicted or untested. If a method improves ranking without supporting the hypothesized mechanism, report the empirical gain but do not claim the mechanism is established.

---

## II.A. Proposal 1 — Decision-Critical Visual Representation for Out-of-Candidate Trajectory Ranking

**Status:** Revised research proposal (2026-12-08); hypotheses chưa được kiểm chứng.  
**Research area:** Computer Vision × End-to-End Autonomous Driving × Test-Time Trajectory Optimization.  
**Primary references:** [TOAD](https://arxiv.org/abs/2606.07170), [DrivoR](https://arxiv.org/abs/2601.05083).

### 1. Motivation and research problem

Các pretrained driving models thường sinh một tập local trajectory candidates từ camera observations và ego status, sau đó sử dụng scorer để lựa chọn trajectory tốt nhất. TOAD mở rộng quá trình này bằng cách dùng pretrained scorer để hướng dẫn test-time search ngoài tập candidates ban đầu.

Một observation quan trọng của TOAD là scorer hoạt động tốt trên native proposals chưa chắc hướng dẫn search tốt trên các trajectories mới. Đây là vấn đề về **ranking generalization beyond the native candidate set**, không đơn thuần là vấn đề optimization algorithm.

Proposal này nghiên cứu một nguyên nhân có thể đến từ visual representation: model có thể biểu diễn tốt cấu trúc tổng thể của scenario (overall scenario structure) nhưng underrepresent các chi tiết thị giác quyết định chất lượng tương đối của từng trajectory (decision-critical visual evidence). Native candidates vốn được generator đề xuất phù hợp với scene và driving priors, nên coarse representation có thể đủ để phân biệt chúng trong nhiều trường hợp. Khi search sinh ra những trajectories khác, các chi tiết cục bộ có thể trở nên quan trọng hơn và scorer có thể đánh giá không đáng tin cậy.

**Research question:** Can enhancing decision-critical visual evidence improve the ranking generalization of pretrained trajectory scorers beyond their native candidate sets?

### 2. Problem formulation

Cho observation $I$ (multi-camera RGB images), ego status và navigation command $s$, pretrained perception encoder $\Phi$, generator $G$, scorer $S$, và local trajectory $\tau$:

$$
Z=\Phi(I),\quad \mathcal T_{\mathrm{nat}}=G(Z,s),\quad \hat r(\tau)=S(Z,s,\tau).
$$

TOAD tạo thêm tập $\mathcal T_{\mathrm{new}}$ thông qua search trên control space. Gọi $r^*(I,s,\tau)$ là trajectory quality được tính bằng offline evaluation protocol (ví dụ các NAVSIM metric components). Đây là oracle theo benchmark, không phải reward thực tế tuyệt đối và không được truy cập tại inference.

Mục tiêu: cải thiện agreement giữa $\hat r$ và $r^*$ trên $\mathcal T_{\mathrm{new}}$, đồng thời bảo toàn hoặc cải thiện chất lượng ranking trên $\mathcal T_{\mathrm{nat}}$.

**Terminology:** Out-of-candidate nghĩa là trajectory không thuộc tập native proposals của observation hiện tại. Điều này không tự động đồng nghĩa với out-of-distribution so với training data. Nếu cần đánh giá distribution shift, phải định lượng novelty/distance riêng.

### 3. Hypotheses

**H1 — Decision-critical underrepresentation.** Pretrained visual representations có thể ưu tiên overall scenario structure hơn các decision-critical local features, làm suy giảm khả năng phân biệt chất lượng của những trajectories cần đánh giá dựa trên fine-grained visual evidence.

**H2 — Ranking generalization.** Failure của scorer trên out-of-candidate trajectories có liên hệ với sự thiếu hụt hoặc thiếu khai thác decision-critical evidence, thay vì chỉ do trajectory novelty.

**H3 — Intervention.** Tăng cường decision-critical visual evidence tại input hoặc feature level có thể cải thiện out-of-candidate ranking và downstream test-time trajectory search mà không cần thay đổi search algorithm.

Các giả thuyết này độc lập với việc TOAD có khuếch đại sai số qua generations hay không. Amplification có thể được đo thêm, nhưng không phải premise bắt buộc.


#### 3.1. Link to TOAD's training-procedure hypothesis

TOAD observes that GTRS-A and SparseDriveV2 scorers guide search poorly relative to DrivoR and hypothesizes that fixed-vocabulary training versus dynamically decoded training trajectories explains the difference. This is not a controlled causal result, nor direct proof of all OOC ranking errors. We propose a possible intermediate mechanism:

`Fixed vocabulary → reduced pressure to distinguish fine-grained, scene-specific trajectory differences → underrepresentation/underutilization of decision-critical evidence → OOC ranking error.`

Conversely, dynamically generated candidates may demand stronger discrimination using local evidence. This is a testable prediction, not an automatic consequence of dynamic sampling. Fixed vocabularies can also contain dense hard negatives; dynamically generated candidates may collapse to a few modes. Measure actual candidate diversity and oracle-margin structure if possible.

**H4 (explanatory hypothesis):** Relative to a comparable fixed-vocabulary scorer, a dynamically trained scorer retains or utilizes more decision-critical visual evidence, and the difference is associated with stronger OOC ranking.

**Predictions:** On the same trajectory pairs, dynamically trained scorers should respond more appropriately (not merely more strongly) to decision-critical interventions; show lower sensitivity to matched irrelevant edits; and exhibit a smaller OOC ranking gap. Evidence enhancement may preferentially improve fixed-vocabulary scorers, although this interaction is not required for H1–H3.

#### 3.2. Controlled evidence for the explanation

- Cross-model screen: GTRS-A and SparseDriveV2 as primary failure cases; DrivoR as positive comparator. Use shared scenes, candidate pairs, benchmark metric targets and matched edits; do not infer causality from this comparison.
- Within-architecture control (paper extension): fix architecture, initialization, training images, score targets, supervision count, objective and optimization schedule; compare fixed vs dynamically generated training banks. Quantify diversity, local candidate spacing, and oracle margins rather than using the vocabulary label as a proxy for fine-grained discrimination. Where feasible match diversity or vary it independently to disentangle fixedness from diversity.
- To test underrepresentation itself, allow the relevant visual encoder layers to learn in this controlled study; training only new heads on the same frozen features tests utilization, not representation formation. This heavier control is optional for the initial project.
- Test whether the observed visual deficit mediates the training-regime difference: enhance or restore evidence while holding candidate pairs fixed, and measure the interaction between regime and ranking improvement. Use clean oracle labels for clean input, and for genuine scene-changing edits use valid counterfactual labels only if available; otherwise report sensitivity, not counterfactual correctness.
- Falsification: if dynamic training improves OOC ranking without reducing the visual deficit, H4's proposed explanatory link is weakened, even if visual enhancement independently helps. If fixed models show no deficit, H1 is weakened.

### 4. Diagnosis and characterization

#### 4.1. Decision-critical evidence

Decision-critical region không đồng nghĩa với mọi foreground object. Một region được xem là relevant nếu thông tin của nó có thể làm thay đổi chất lượng tương đối của hai candidate trajectories trong scene hiện tại. Ví dụ: vật cản chỉ nằm trên một trajectory, road boundary bị một trajectory cắt qua, tín hiệu giao thông có liên quan đến hướng di chuyển.

Có thể xác định region bằng annotations cho diagnosis, hoặc pretrained detector/segmenter, camera calibration và trajectory projection cho method. Oracle annotations không được sử dụng khi đánh giá inference method nếu không phải input được phép.

#### 4.2. Controlled visual interventions

- Mask hoặc blur decision-critical regions.
- Mask hoặc blur non-critical regions với diện tích, vị trí/độ nổi bật và cường độ perturbation được kiểm soát khi có thể.
- Random masks có cùng budget; appearance-only perturbations giữ nguyên cấu trúc giao thông.
- Nếu khả thi, sử dụng counterfactual edits hợp lý (ví dụ thay đổi trạng thái vật thể hoặc tín hiệu), có xác minh rằng thay đổi thực sự ảnh hưởng đến trajectory pair.
- Trong multi-camera settings, kiểm soát việc cùng một vật thể vẫn xuất hiện ở camera khác.

Giữ nguyên ego status, candidate trajectories, scorer weights và search seeds khi cần cô lập tác động của visual evidence. Tách perturbation trên scorer khỏi perturbation trên generator.

#### 4.3. Ranking sensitivity

Với hai trajectories $\tau_i,\tau_j$, định nghĩa score margin:

$$
m_{ij}(I)=S(\Phi(I),s,\tau_i)-S(\Phi(I),s,\tau_j).
$$

Với region $D$ bị can thiệp:

$$
\Delta_{ij}(D)=|m_{ij}(I)-m_{ij}(I_{\setminus D})|.
$$

Đo cả margin change, preference flip, pairwise ranking accuracy và quan hệ giữa sensitivity với oracle ranking error. Không kỳ vọng mọi relevant mask đều phải đảo ranking: hướng thay đổi chỉ có thể xác định rõ khi có counterfactual hợp lệ và nhãn tương ứng.

**Interpretation:** Nếu xóa một region có liên quan rõ ràng mà ranking gần như không đổi, đó là evidence về thiếu functional sensitivity. Nó chưa đủ chứng minh encoder đã làm mất thông tin: scorer có thể không sử dụng thông tin vẫn còn trong features, evidence có thể dư thừa, hoặc intervention không hợp lệ.

#### 4.4. Distinguishing representation from utilization

- Probe frozen representations để kiểm tra recoverability của các thông tin như object position, occupancy, boundary, traffic signal state.
- So sánh probes trên patch features trước compression và scene tokens sau compression, với capacity và protocol được kiểm soát.
- Feature intervention hoặc activation patching (nếu khả thi) để kiểm tra liệu khôi phục local evidence có cải thiện ranking hay không.
- Phân tầng kết quả theo khoảng cách tới native candidate set, scenario type và mức độ decision-critical evidence.

### 5. Proposed method (open design)

Tăng mức biểu diễn của decision-critical features, thay vì chỉ thêm một visual penalty độc lập vào TOAD. Các lựa chọn ban đầu:

- ROI magnification: crop/zoom các vùng có ý nghĩa, hoặc mở rộng bounding box để bảo toàn context; không chỉnh hình học ảnh một cách thiếu kiểm soát.
- Evidence-aware token allocation: ưu tiên token budget hoặc trọng số cho decision-critical regions, giảm dư thừa ở background.
- Trajectory-conditioned feature aggregation: tổng hợp evidence khác nhau theo trajectory đang được đánh giá.
- Lightweight visual refiner/adaptor nếu cần tương thích với pretrained scorer.

Một formulation tổng quát:

$$
Z'_\tau=\mathcal F(\Phi(I),I,s,\tau),\quad \hat r'(\tau)=S(Z'_\tau,s,\tau).
$$

Giữ nguyên generator, backbone và TOAD trong MVP. Ưu tiên training-free intervention nếu khả thi, nhưng cho phép train lightweight refiner nếu evidence enhancement cần learned adaptation. Không đặt training-free toàn hệ thống là constraint bắt buộc của proposal.

Nếu train refiner, sử dụng oracle ranking/task supervision và regularization bảo toàn năng lực ban đầu. Không chỉ dùng consistency loss: scorer không nên bất biến trước những thay đổi thực sự có ý nghĩa đối với driving.

### 6. Experimental design

#### Stage A — Diagnosis (no additional training required)

1. Reproduce native scorer và TOAD trên pretrained planner/checkpoint khả dụng.
2. Cache native candidates và các search-generated candidates, sử dụng nhiều seeds và mức perturbation trong control space.
3. Tính offline oracle metrics cho cùng candidate bank; so sánh native, new-only và mixed ranking.
4. Thực hiện visual interventions và đo pairwise ranking sensitivity, ranking error và mối quan hệ giữa hai đại lượng.
5. Nếu cần, thực hiện representation probes để phân biệt underrepresentation và underutilization.

#### Stage B — Evidence enhancement

So sánh original scorer, random/area-matched enhancement, uniform resolution or token allocation (nếu khả thi), decision-critical enhancement và các biến thể refiner. So sánh cùng candidate bank, backbone, score supervision và budget phù hợp; tách riêng ảnh hưởng của training bổ sung khỏi ảnh hưởng của region selection.

#### Stage C — Integration with TOAD

Thay scorer bằng phiên bản dùng enhanced representation; giữ CEM, initial candidates, số generations, population size và regularization như baseline. Đánh giá selected trajectory bằng official protocol. So sánh cả performance trước và sau search.

### 7. Evaluation and baselines

| Component | Plan |
|---|---|
| Initial benchmark | NAVSIM, ưu tiên v2 nếu checkpoint và pipeline tương thích |
| Base planner | GTRS-A và SparseDriveV2 (primary failure cases); DrivoR (positive comparator / smoke test) |
| Baselines | Original scorer, original TOAD, random/area-matched enhancement, uniform enhancement |
| Primary metrics | Pairwise ranking accuracy, Kendall's tau-b, Spearman correlation, top-1 regret (oracle best minus selected oracle score) |
| Analysis | Native vs new-only vs mixed ranking, near-ties, distance from native proposals, per-scene breakdown |
| Downstream | Official PDMS/EPDMS phù hợp benchmark version; collision, progress, comfort và các components khác |
| Statistical protocol | Scene-level aggregation/paired confidence intervals; separate train/validation/test scenes; report multiple seeds |

Kendall/Spearman và ranking accuracy cần xử lý ties một cách nhất quán; có thể báo cáo riêng các pairs có oracle margin đủ lớn.

### 8. Falsification and risks

- Nếu relevant interventions làm scorer thay đổi phù hợp với oracle và không có liên hệ với ranking errors, H1/H2 suy yếu.
- Nếu probes cho thấy information recoverable nhưng scorer không dùng, chuyển interpretation từ underrepresentation sang underutilization; không tuyên bố information loss.
- Nếu enhancement chỉ giúp native ranking hoặc không giúp search ở cùng configuration, H3 không được xác nhận.
- Mask/blur có thể gây distribution shift nhân tạo; cần matched controls và edits thực tế hơn khi khả thi.
- Novelty chưa được xác nhận qua systematic literature review; các nghiên cứu về visual grounding, counterfactual driving và scorer generalization là related work cần đối chiếu.

### 9. Expected contribution

1. Characterization of decision-critical visual evidence in pretrained trajectory scorers, particularly for out-of-candidate ranking.
2. Evidence-driven explanation of a potential visual bottleneck behind ranking generalization failures, nếu hypotheses được xác nhận.
3. A visual evidence enhancement method that improves ranking and downstream trajectory search without changing the optimizer.

**Scope:** Computer Vision and ranking generalization. Không đưa efficiency hoặc inference acceleration vào motivation/contribution. TOAD là downstream evaluation framework và baseline, không phải đối tượng cần sửa optimizer.

---

## II.B. Proposal 2 — Truncated Scorer for Out-of-Candidate Trajectory Ranking

**Status:** Revised research proposal (2026-12-08); hypotheses chưa được kiểm chứng.  
**Research area:** Computer Vision × End-to-End Autonomous Driving × Test-Time Trajectory Optimization.  
**Primary references:** [TOAD](https://arxiv.org/abs/2606.07170), [DrivoR](https://arxiv.org/abs/2601.05083).

### 1. Motivation and research problem

TOAD sử dụng pretrained trajectory scorer để hướng dẫn search ngoài native candidate set. Tuy nhiên, scorer hoạt động tốt trên native candidates không đảm bảo đánh giá đáng tin cậy các trajectories mới được sinh ra trong quá trình search.

Proposal này nghiên cứu **representation degradation / specialization across network depth**. Intuition là quá trình xử lý visual inputs qua nhiều transformer blocks có thể làm một số thông tin ban đầu trở nên khó truy xuất. Những final representations phù hợp với task hoặc candidate distribution mà model được train chưa chắc tối ưu cho việc đánh giá trajectories mới.

Do đó, có thể tồn tại một intermediate representation có năng lực ranking generalization tốt hơn final representation. Thay vì train lại backbone, ta sử dụng một **truncated scorer** xây dựng từ prefix của pretrained network và một lightweight scoring head.

**Research question:** Can truncated representations of pretrained driving models yield more reliable out-of-candidate trajectory ranking than their full-depth representations?

Không nghiên cứu efficiency. Truncation là công cụ chọn representation, không phải công cụ giảm latency. Không mặc định model sâu hay lớn luôn kém hơn model nhỏ.

### 2. Problem formulation

Cho visual observation $I$, ego status/navigation command $s$, pretrained feature extractor gồm $L$ blocks:

$$
Z^{(l)}=\Phi_{1:l}(I),\qquad l\in\{1,\ldots,L\}.
$$

Định nghĩa họ scorers:

$$
S_l(I,s,\tau)=h_{\theta_l}(Z^{(l)},s,\tau).
$$

Mỗi $h_{\theta_l}$ là một lightweight scoring head có giao diện và capacity được kiểm soát. Các pretrained blocks được freeze. Generator vẫn là pretrained generator đầy đủ và không bị thay đổi.

Với native candidate set $\mathcal T_{\mathrm{nat}}$ và search-generated candidates $\mathcal T_{\mathrm{new}}$, mục tiêu là chọn truncation depth dựa trên validation performance:

$$
l^*=\arg\max_l\operatorname{RankAcc}_{\mathrm{new,val}}(S_l),
$$

có thể bổ sung constraint bảo toàn native ranking. Sau đó đánh giá $S_{l^*}$ trên held-out test scenes và tích hợp vào TOAD.

Out-of-candidate nghĩa là không thuộc native proposals của scene hiện tại; không tự động đồng nghĩa với OOD so với toàn bộ training distribution.

### 3. Hypotheses

**H1 — Layer-wise information accessibility.** Một phần visual information có thể trở nên khó truy xuất hơn qua các deeper transformer layers. Mức độ và loại thông tin thay đổi theo depth, không giả định mất thông tin đơn điệu hay mất hoàn toàn.

**H2 — Representation specialization.** Final representations có thể chuyên biệt hóa theo mục tiêu driving generation hoặc scoring distribution ban đầu, trong khi intermediate representations có thể generalize tốt hơn cho evaluation của out-of-candidate trajectories.

**H3 — Truncated scorer.** Với cùng scoring head architecture, supervision và candidate training distribution, một intermediate-layer scorer có thể đạt out-of-candidate ranking tốt hơn full-depth scorer. Sự cải thiện này có thể chuyển thành driving performance tốt hơn khi sử dụng trong TOAD.

H1 và H2 là các giả thuyết cơ chế. H3 là giả thuyết phương pháp có thể kiểm chứng độc lập. Việc chứng minh H3 không tự động chứng minh H1/H2.


#### 3.1. Link to TOAD's training-procedure hypothesis

TOAD reports that some fixed-vocabulary scorers (GTRS-A, SparseDriveV2) guide search poorly, while DrivoR performs better, and hypothesizes that training on fixed versus dynamically generated trajectories explains this difference. Our distinct mechanism hypothesis is that the training regime may affect how information becomes accessible across network depth:

`Fixed vocabulary → specialization to the training candidate distribution → reduced recoverability of generalizable information in deeper layers → OOC ranking failure.`

Dynamic trajectories may provide a learning signal that preserves more generalizable information through depth. This is not guaranteed: both regimes may specialize, and dynamic proposals need not be diverse. We do not assume monotonically decreasing information or identify a specific semantic region that must be lost.

**H4 (explanatory hypothesis):** In a controlled comparison, fixed-vocabulary training produces a larger degradation of OOC ranking from the best intermediate layer to the final layer than dynamic training. Truncation may therefore provide a larger benefit for fixed-vocabulary models. This prediction supplements, rather than replaces, the primary truncated-scorer hypothesis.

#### 3.2. Testing the explanation

- Compare fixed-vocabulary GTRS-A/SparseDriveV2 (where arbitrary trajectory interface permits) with dynamic DrivoR on identical scene/candidate banks. Map depths by functional stage or relative depth, not absolute layer index; report architecture differences. SparseDriveV2 uses a convolutional backbone, so probe meaningful stages or its transformer/scoring stack rather than assuming a ViT architecture. Start with DrivoR for hook/debugging, then prioritize a failed scorer for the central result.
- Train equivalent lightweight heads at early/mid/late/final layers on identical data and labels; do not compare a new intermediate head only against the original frozen scorer. Keep generator unchanged. Use matched token/readout interfaces where possible; report differences otherwise.
- Define the validation-selected depth l* and measure the held-out gain $G=\operatorname{RankAcc}_{new}(S_{l^*})-\operatorname{RankAcc}_{new}(S_L)$. Compare G and the depth curves across training regimes, with paired scene-level uncertainty. Do not select l* on test.
- Within-architecture control (paper extension): same architecture, initialization, data, training objective, candidate supervision count and compute; vary fixed versus dynamically generated training trajectories and measure actual diversity. To claim that training procedure changes representations, train the relevant layers under each regime. A head-only controlled experiment with shared frozen features can test utilization but cannot establish depth-wise representation formation.
- Falsification: if both regimes have similar depth curves or dynamic training does not reduce the late-layer drop, the explanatory link is unsupported. If a truncated head improves on a matched final-layer head regardless of training regime, the primary method hypothesis may still hold. Better reconstruction alone is not evidence of better ranking; compare oracle ranking directly.

### 4. Diagnosis and characterization

#### 4.1. Layer-wise visual information recoverability

Trích xuất activations ở nhiều transformer depths từ frozen pretrained model. Sử dụng cùng nhóm probes, supervision và protocol để đo khả năng khôi phục các thuộc tính của visual observations, ví dụ:

- Low-level appearance hoặc local spatial information (reconstruction / patch correspondence).
- Geometric information (depth, object localization nếu có ground truth phù hợp).
- Semantic information (object/category/road structure probes).
- Perturbation sensitivity: thay đổi input bằng masks, blur hoặc appearance perturbations và đo phản ứng của layer features.

Proposal 2 không yêu cầu xác định trước decision-critical regions hay chứng minh riêng chúng bị mất. Mục tiêu là hiểu layer-wise accessibility của visual information nói chung và quan hệ với khả năng ranking.

Có thể khảo sát attention maps, activation statistics, effective rank, feature similarity và activation patching để hình thành mechanism explanations. Attention maps không phải bằng chứng đầy đủ về information loss. Probing chỉ đo recoverability trong giới hạn probe/data; không đồng nghĩa với đo mutual information tuyệt đối.

#### 4.2. Layer-wise ranking characterization

Train các scoring heads cùng kiến trúc trên cached features tại các depths $l$. Đánh giá riêng:

$$
A_l^{\mathrm{nat}}=\operatorname{RankAcc}(S_l;\mathcal T_{\mathrm{nat}}),\qquad
A_l^{\mathrm{new}}=\operatorname{RankAcc}(S_l;\mathcal T_{\mathrm{new}}).
$$

Và mixed-set ranking (pairs gồm native và new trajectories). Kiểm tra liệu có intermediate depth mà $A_l^{\mathrm{new}}$ tốt hơn $A_L^{\mathrm{new}}$, kể cả khi native ranking không tăng.

Không giả định trước hình dạng đường cong. Monotonic improvement, intermediate peak hoặc không có khác biệt đáng kể đều là kết quả hợp lệ.

#### 4.3. Linking information to ranking

So sánh layer-wise probing với layer-wise ranking. Nếu recoverability giảm ở deeper layers đồng thời ranking generalization suy giảm, đó là evidence ban đầu nhưng chưa đủ chứng minh quan hệ nhân quả.

Nếu khả thi, thực hiện controlled interventions: remove/restore feature components hoặc activation patching, sau đó đo ranking trên cùng candidates. Kiểm soát probe capacity và distribution shift do intervention. Không cần đưa ra kết luận 'model quên tri thức' nếu chỉ quan sát được sự thay đổi của probe performance.

### 5. Proposed method — Truncated Scorer

```text
                         Frozen pretrained model
Input (I, s) ──> Block 1 ──> ... ──> Block l* ──> ... ──> Block L
                                        │                     │
                                        │                     └──> Original generator
                                        │                               │
                                        └──> Lightweight scorer <──────┘
                                               │  (candidate trajectories)
                                               └──> TOAD search / selection
```

1. Giữ nguyên pretrained generator và initial proposals.
2. Chọn một prefix/intermediate representation của pretrained network dựa trên validation ranking generalization.
3. Gắn lightweight trajectory-conditioned scoring head nhận $Z^{(l^*)}$, ego status và candidate trajectory.
4. Freeze toàn bộ pretrained weights, chỉ train scoring head (và adaptor nếu cần cho interface).
5. Thay learned scorer trong TOAD bằng truncated scorer, giữ nguyên CEM và các search settings.

Không có yêu cầu thay generator hoặc huấn luyện lại backbone. Truncation ở đây là bỏ qua suffix **trên scoring path**, không loại bỏ suffix cần thiết cho generator.

**Architecture caveat:** DrivoR có shared perception encoder và trajectory/scoring decoders riêng. Cần audit implementation để chọn layer tap phù hợp (ví dụ backbone blocks hoặc generator representations trước khi trở nên trajectory-specific). Không mặc định generator decoder có thể thay thế scorer trực tiếp. Nếu dùng generator-specific features, phải kiểm tra chúng hỗ trợ đánh giá arbitrary trajectories, thay vì chỉ nhận diện các native slots. Chọn chính xác truncation interface sau khi kiểm tra code.

### 6. Training protocol

Sử dụng benchmark-derived oracle score $r^*(I,s,\tau)$ làm supervision offline. Không sử dụng oracle score khi inference.

Ví dụ pairwise ranking loss trên pairs có oracle margin đủ lớn:

$$
\mathcal L_{\mathrm{rank}}=\mathbb E_{r_i^*>r_j^*}\log\left(1+\exp[-(S_l(\tau_i)-S_l(\tau_j))]\right).
$$

Có thể kết hợp regression hoặc component-wise supervision nếu cần tương thích với TOAD score composition.

**Controlled comparison:** mọi depth dùng cùng train/validation/test scenes, candidate bank, target scores, head capacity, optimizer, training budget và sampling policy. Nếu kích thước hoặc số token khác nhau, dùng standardized readout/adaptor và kiểm soát capacity; tách ảnh hưởng của token compression khỏi depth khi có thể.

Hai training settings:

- Native-only supervision: kiểm tra generalization sang trajectories ngoài candidate set khi head chưa được train trên search-generated candidates.
- Matched expanded supervision: kiểm tra liệu intermediate representation còn ưu thế khi mọi heads được train trên cùng native + generated candidates, đánh giá trên held-out scenes/candidate generation regimes.

Không để search-generated samples của test scenes lọt vào training. Chọn depth trên validation, không chọn trên test. Không so sánh head mới có supervision bổ sung với original scorer rồi quy toàn bộ cải thiện cho truncation.

### 7. Experimental design

#### Stage A — Architecture audit and cached data

- Reproduce pretrained generator/scorer và TOAD trên một checkpoint phù hợp.
- Xác định transformer layers, feature shapes và trajectory-conditioning interface.
- Cache activations ở một số depths (early, middle, late, final); cache candidate trajectories và offline oracle supervision.
- Dùng candidate banks được tạo từ native proposals và các fixed search/perturbation procedures với nhiều seeds.

#### Stage B — Layer-wise analysis

- Đánh giá information recoverability và perturbation sensitivity trên frozen features.
- Train cùng loại lightweight heads ở từng depth, bao gồm full-depth control.
- Đo native/new/mixed ranking, top-1 regret và ranking theo khoảng cách đến native candidate set.
- Nếu có intermediate peak ổn định, kiểm tra cơ chế và reproducibility trên các scenarios, seeds hoặc pretrained architectures khác.

#### Stage C — Truncated scorer within TOAD

- Original planner + original scorer + TOAD.
- Original planner + new full-depth scoring head + TOAD.
- Original planner + truncated scoring head + TOAD.
- Optional: multi-layer readout như diagnostic control để kiểm tra liệu thông tin ở nhiều layers bổ trợ nhau không.

Giữ nguyên initial proposals, search settings, sampling seeds và regularization. Đảm bảo score scale/metric composition tương thích; nếu cần calibration, áp dụng protocol công bằng cho các learned heads và chỉ sử dụng training/validation data.

### 8. Evaluation and baselines

| Component | Plan |
|---|---|
| Initial benchmark | NAVSIM, ưu tiên v2 nếu tương thích |
| Initial planner | DrivoR để debug; GTRS-A/SparseDriveV2 là primary failure cases, nếu interface hỗ trợ |
| Core baselines | Original scorer, new full-depth head, truncated heads at different depths, original TOAD |
| Primary metrics | Pairwise ranking accuracy, Kendall's tau-b, Spearman correlation, top-1 regret |
| Analysis | Native/new/mixed, ties, trajectory novelty, layer-wise feature probes |
| Downstream | Official PDMS/EPDMS đúng benchmark version, metric components |
| Statistical protocol | Paired scene-level comparisons, multiple seeds, held-out test scenes |

Nếu dùng pairwise metrics, xử lý ties và oracle margins nhất quán. Báo cáo both native ranking và out-of-candidate ranking để xác định trade-off, nếu có.

### 9. Falsification and risks

- Nếu full-depth head ngang hoặc tốt hơn tất cả truncated heads dưới controlled protocol, H3 không được xác nhận.
- Nếu intermediate features có khả năng reconstruct tốt hơn nhưng không giúp ranking, recoverability không đủ để giải thích ranking generalization.
- Nếu lợi ích chỉ xuất hiện khi head có thêm supervision/capacity khác baseline, chưa thể quy lợi ích cho truncation.
- Nếu layer interface hoặc token count khác nhau, tác động của depth có thể bị confound bởi readout hoặc compression; cần matched controls.
- Nếu ranking cải thiện nhưng TOAD không cải thiện, cần phân tích score calibration, search distribution và optimization dynamics; không tự động kết luận ranking improvement vô giá trị.
- Novelty chưa được xác nhận qua systematic literature review; cần đối chiếu layer-wise representation analysis, intermediate-feature readouts và trajectory scorer generalization.

### 10. Expected contribution

1. A systematic layer-wise characterization of visual information accessibility and trajectory ranking generalization in pretrained driving models.
2. Evidence on whether intermediate representations generalize better than final representations for out-of-candidate trajectory evaluation.
3. A truncated scorer with frozen pretrained blocks and a lightweight trained head, evaluated within an unchanged TOAD search pipeline.

**Scope:** Ranking generalization, not efficiency. Không có mục tiêu speedup, pruning for acceleration hay adaptive compute. Không yêu cầu chứng minh riêng decision-critical visual information bị mất; đây là proposal độc lập với Proposal 1.

---

## III. Shared reproduction resources and H100 runbook
| Resource | Official link | Role / status |
|---|---|---|
| TOAD | https://github.com/valeoai/TOAD | Public runnable code; frozen scorer + CEM |
| TOAD portable README | https://github.com/valeoai/TOAD/blob/main/drivor_cem_portable/README.md | Standalone synthetic-input smoke test, no NAVSIM dataset required |
| DrivoR | https://github.com/valeoai/DrivoR | Dynamic-proposal positive comparison and scorer |
| DrivoR weights | https://github.com/valeoai/DrivoR/releases | NAVSIM v1/v2 weights |
| DrivoR NAVSIM v2 checkpoint used by TOAD | https://github.com/valeoai/DrivoR/releases/download/Scaling/nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth | ~292 MB; paper/repo baseline EPDMS 54.6 |
| DINOv2 backbone | https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m | ~85 MB for portable weights |
| DriveTTO paper / code page | https://arxiv.org/abs/2611.29205 ; https://github.com/Rtwotwo/DriveTTO | Training-free search; public repository currently shows website/docs/demos, not a verified runnable optimizer implementation. No independent DriveTTO weights needed in principle; do not assume reproducibility yet. |
| GTRS | https://github.com/NVlabs/GTRS ; https://github.com/NVlabs/GTRS/blob/master/docs/gtrs_inference.md | Fixed-vocabulary scorer comparison; confirm exact GTRS-A variant/checkpoint against TOAD before running |
| SparseDriveV2 | https://github.com/swc-17/SparseDriveV2 ; https://github.com/swc-17/SparseDriveV2/blob/main/docs/train_eval.md | Additional fixed-vocabulary comparator |
| SparseDriveV2 v2 checkpoint | https://huggingface.co/wenchaosun/SparseDriveV2/blob/main/sparsedrive_navsimv2_90p3.ckpt | Public candidate checkpoint; exact equivalence to TOAD Table V not yet verified |
| NAVSIM | https://github.com/autonomousvision/navsim ; https://github.com/autonomousvision/navsim/blob/main/docs/install.md ; https://github.com/autonomousvision/navsim/blob/main/docs/splits.md | Official evaluation and data |

### Step 0 — Smoke test without data

Use a CUDA-enabled environment on an allocated GPU node, not the login node. The following follows the official portable README. Use a separate environment for full NAVSIM if dependencies conflict. If Slurm/procfs problems on the cluster persist, resolve them before launching. Commands have not been executed on the user's H100.

```bash
nvidia-smi
git clone https://github.com/valeoai/TOAD.git
cd TOAD/drivor_cem_portable
# Use a CUDA-enabled Python environment; install the matching PyTorch build first if needed.
pip install -r requirements.txt
pip install huggingface_hub
mkdir -p checkpoints weights/vit_small_patch14_reg4_dinov2.lvd142m
wget -O checkpoints/epoch_29_54.6.ckpt \
  https://github.com/valeoai/DrivoR/releases/download/Scaling/nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth
hf download timm/vit_small_patch14_reg4_dinov2.lvd142m \
  model.safetensors config.json \
  --local-dir weights/vit_small_patch14_reg4_dinov2.lvd142m
python -m navsim.agents.utils.drivor_cem_standalone \
  --batch-size 1 --num-proposals 64 --cem-iterations 5 --cem-samples 64
```

If `hf` is unavailable in an older huggingface_hub installation, use `huggingface-cli download` instead. Smoke test uses synthetic inputs; it validates imports, checkpoint loading and CEM execution, not driving quality.

### Step 1 — Real data and official evaluation

Use the official TOAD repository's full installation instructions (Python 3.9, PyTorch 2.1.0/cu121 per README) and NAVSIM documentation. The portable package is not the official evaluator. Keep experiment environments separate; use the same data/evaluator revision for all baselines. Record `git rev-parse HEAD`, checkpoint hash, CUDA/PyTorch versions, and seeds. Pin NumPy 1.26.4 and rebuild the metric cache if affected by the documented `Os` issue.

| Split | Logs | Sensors | Use |
|---|---:|---:|---|
| warmup_two_stage | 27 MB | 1.2 GB | Smoke/debug; official warmup |
| navhard_two_stage | 892 MB | 31 GB | Main v2 evaluation |
| navtest | 983 MB | 223 GB | v1 evaluation, not required tonight |
| navtrain | 14 GB | 300 GB without history / 445 GB with history | Training only if needed later |

These are official listed component sizes, not a guarantee of complete on-disk/download footprint. Maps, environment, temporary archives, metric caches and any required original sensor blobs are additional. Inspect actual split layout and download scripts before starting; do not assume 31 GB covers every dependency. Do not train or select hyperparameters on official test/warmup sets. For trained heads use separate train scenes and a held-out validation set.

From the full TOAD repo, download maps and the chosen split per install docs; set `NUPLAN_MAP_VERSION`, `NUPLAN_MAPS_ROOT`, `NAVSIM_EXP_ROOT`, `NAVSIM_DEVKIT_ROOT`, `OPENSCENE_DATA_ROOT`; then run the metric caching script and the evaluation command in the official README. Check the caching script's split settings before executing. Default v2 recipe uses `run_pdm_score_gpu_v2.py`, `train_test_split=navhard_two_stage`, `agent=drivoR`, `proposal_num=64`, `use_cem=true`, `cem_num_iterations=5`, `cem_num_samples=64`, `cem_num_elites=8`, seed 2. Copy all other architecture/metric overrides from the README rather than guessing. Run a matched baseline with CEM disabled, and confirm outputs on a handful of tokens before scaling up. Official full evaluation used 8 A100 GPUs; one H100 is a practical smoke-test/diagnostic target, not a verified full reproduction configuration.

### Step 2 — Shared diagnostic candidate bank

Start on a small fixed scene subset (e.g. 20–50 for debugging, then 100–300 for preliminary diagnosis). For every scene store candidate IDs, native proposals, ego state, seed, CEM candidates per generation, raw predicted metric components, score composition, and offline oracle components. Add controlled control-space perturbations from multiple native seeds (not just the top-ranked one) and distance bins. Keep a common candidate bank across scorers and image/layer interventions; include native-vs-new pairs, and separate scorer-driven sampling from independent perturbations to avoid selection bias. Check arbitrary-trajectory scoring support: if a fixed-vocabulary scorer only returns vocabulary-indexed logits and cannot accept arbitrary trajectories, document this as an interface limitation rather than reporting invented OOC rankings. Any adapter/head needed for arbitrary scoring is a distinct intervention and must have a matched control.

### Compute expectations and limitations

DrivoR + backbone weight downloads total roughly 377 MB for the portable setup. GPU inference is much lighter than training the base planner; the official project reports ~1.9 ms additional TOAD latency on DrivoR (A100), which is not an end-to-end dataset runtime. CPU oracle evaluation, disk I/O, map caching, repeated image interventions, and activation storage can dominate. Benchmark measured throughput on 20–50 scenes before estimating full runs. Save compressed selected activations rather than all dense tokens across all layers; record dtype/shape and estimate disk requirements before scaling. Both diagnosis and lightweight head/refiner experiments are targeted for tonight under the shared schedule; trained components require separate permitted training scenes and offline labels. If unavailable, mark those experiments blocked. The commands and resource links were inherited from the v2 proposals; this merged document has not executed them or reverified live availability. Audit them at launch.


---

## IV. Autonomous hypothesis discovery if both proposals fail

**Trigger:** Both proposals are contradicted or their tested interventions fail to produce a meaningful OOC ranking gain. If both are blocked/inconclusive, use the same discovery process with available evidence but report that the originals were not falsified. Do not stop after a negative result. If one proposal succeeds, prioritize confirming it on independent data and complete a bounded follow-up on the other only if time permits.

### IV.1. Derive hypotheses from measured failures

Inspect per-scene and per-pair errors, candidate novelty, oracle margin, visual intervention response, layer probes, metric components and the fixed/dynamic contrast. Select the most plausible alternative mechanisms based on these observations, not on an arbitrary desire for a new module. The following are starting points, not mandatory conclusions:

| Observed pattern | Candidate hypothesis | Fast discriminating experiment |
|---|---|---|
| Visual probes recover object/geometry information but ranking is insensitive | Scorer underutilizes available evidence rather than encoder losing it | Mask/restore or replace selected activations; compare a trajectory-conditioned readout against matched full-depth head |
| No single depth wins but different depths recover complementary evidence | Ranking requires multiple abstraction levels rather than truncation alone | Matched-capacity early+late readout versus single-layer heads; keep supervision identical |
| Global features distinguish routes, but near-identical candidates with different collision outcomes are misranked | Scorer fails at local trajectory–scene interaction, not generic visual semantics | Compare projected trajectory corridor features with equal-budget random regions and global pooling; stratify by oracle margin |
| Predictions follow native trajectory prototypes despite visual changes | Trajectory priors or identity-dependent shortcut dominate | Compare ego/trajectory-only head, image-conditioned head and scene-shuffled features on matched candidates; control route and ego state |
| Errors concentrate in certain oracle components or near ties | Component-specific grounding or score composition, not generic information loss | Measure collision/progress/etc. ranking separately; compare component readouts and controlled score recomposition on validation only |
| Search-generated samples fail, independent samples of equal novelty do not | Adaptive search selects scorer errors (selection-induced shift) | Compare independent perturbation and CEM pools matched for distance, oracle margin and feasibility; measure score error by generation |

Add new hypotheses freely if the actual findings justify them. A new hypothesis may contradict both original ideas. Do not assume attention weights alone measure importance, do not infer spurious correlation from sensitivity alone, and do not treat an arbitrary new trajectory as OOD merely because it is outside a finite set.

### IV.2. Bounded iterative research loop

1. Write the observed failure **F**, precise hypothesis **H**, and a competing explanation; state what result would falsify H.
2. Design a minimal controlled experiment **C** with a primary metric, baseline and expected direction. Use existing caches first; do not download a large new dataset or train a full model without approval.
3. Implement and actually run C; save raw outputs, code/config and the result. If C is positive, attempt a lightweight intervention **A** and evaluate it against the strongest relevant matched control. If negative, reject/revise H using the evidence and try another explanation.
4. Aim for at least two distinct alternative hypothesis tests if budget and data permit; use development scenes for exploration, then a previously untouched confirmation split for the strongest new result if feasible. If no untouched split remains, label all fallback findings exploratory.
5. Stop at the compute/time limit or once a convincing new signal has been confirmed and documented. Negative outcomes and blockers are legitimate outputs; never invent scores or claim that a command was executed when it was not.

### IV.3. Required output artifacts

Use a persistent experiment directory, e.g. `runs/toad_visual_grounding_<timestamp>/` (on the user's project filesystem). At minimum deliver:

- `protocol.md`: predeclared hypotheses, data splits, metrics, thresholds and planned controls.
- `environment.txt`, `commands.log`, `configs/`: repository commit IDs, exact checkpoints/hashes, dependencies, seeds, commands and errors.
- `candidate_bank/`, `metrics/`: reusable candidate IDs, source/novelty bins, offline oracle components, raw scores, matched region/depth interventions and per-scene metrics; keep sensitive or large raw inputs outside the report.
- `checkpoints/`: trained heads/refiners (if actually trained), with matching config and selected validation metric.
- `figures/`: OOC ranking vs native distance, region intervention comparisons, layer-wise ranking curve, fixed/dynamic comparison and downstream TOAD results wherever available; include sample sizes and uncertainty.
- `hypothesis_log.md`: each attempted hypothesis, controlled experiment, outcome, alternative explanation and decision, including failed runs and fallback tests.
- `FINAL_REPORT.md`: executive summary, baseline reproduction status, side-by-side Proposal 1/2 verdicts, actual dataset/model coverage, fixed/dynamic evidence vs causal limitations, downstream results, alternative hypotheses tested, strongest next proposal, unresolved blockers and reproducible commands. Include wall-clock/VRAM only as execution metadata, not a research contribution.

A report that only lists planned experiments is not completion. If data or system failures prevent experiments, deliver the executed subset with concrete logs and an explicit blocked status. Do not substitute synthetic demonstrations for driving evidence.
