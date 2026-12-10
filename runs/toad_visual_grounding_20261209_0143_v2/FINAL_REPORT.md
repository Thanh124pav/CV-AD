# TOAD visual grounding — executed preliminary study

Completed UTC: 2026-12-09T02:54:58.252659+00:00

## Executive decision

- Proposal 1, trained corridor readout vs matched global control: **Joint contract not met: native-ranking loss exceeds the allowed 1 pp**.
- Proposal 2, DrivoR backbone truncation vs matched final-depth head: **Joint contract not met: native-ranking loss exceeds the allowed 1 pp**.
- Proposal 2, GTRS decoder truncation: **Joint contract not met: top-1 regret worsens**.
- Aligned functional-stage DrivoR decoder control: **Tested method failed the +2 pp practical ranking-gain contract**.

These are actual real-scene runs. A mechanism is not established by a trained-head gain, RGB reconstruction, or mask sensitivity alone. The study is a log-disjoint development experiment; it is not a full NAVHARD benchmark and reports no EPDMS.

## Coverage and integrity

- Scenes: {'train': 89, 'test': 39, 'val': 29}; logs: {'train': 7, 'val': 2, 'test': 3}. Official navtrain metadata, OpenScene revision a76f840b65e972bc45e56c2adced897498e9a026. Train/validation/test assignments were frozen before supervision.
- Shared full bank: 577 deduplicated 4-second trajectories per scene; 201 labelled IDs per scene, 31,557 total final labels. Labelled source totals: {'native': 10048, 'independent': 5024, 'cem': 6280, 'cem_mean': 157, 'gtrs_native_top64': 10048}. All native sets, independent perturbations and all five CEM generations remain represented.
- The common 73-candidate OOC subset excludes both models’ native subsets; all fixed/dynamic comparisons on this subset use identical candidate pairs and oracle targets. GTRS own-native diagnostic subset is top64 from its 8192-entry vocabulary, not its full vocabulary.
- All fitted heads/refiners/probes use permitted navtrain development logs. These test logs are held out for newly fitted heads, **not guaranteed unseen during pretrained planner training**. No warmup/navhard/navtest oracle labels were used for fitting or selection.
- Canonical metric: upstream NAVSIM-v2 **raw single-stage PDMS**, human_penalty_filter=False, log-replay traffic, two-frame extended comfort excluded. Oracle progress is normalized against the fixed PDM reference per candidate. Full two-stage synthetic continuations are unavailable, so this is **not EPDMS**.
- Every scene’s batched oracle was checked against three official per-candidate calls. Original v1 NumPy 1.23.5 labels were invalid due to a failed pseudoinverse sanity check and were quarantined; final labels use NumPy 1.26.4 and upstream float64 LQR. TOAD-fork float32 inverse labels are separately archived and never mixed with canonical head supervision.
- Test eligible pair totals: {'drivor': {'native_pairs': 60336, 'new_pairs': 272601, 'mixed_pairs': 265661, 'eligible_ooc_scenes': 39, 'eligible_native_scenes': 39}, 'gtrs': {'native_pairs': 56181, 'new_pairs': 280251, 'mixed_pairs': 262166, 'eligible_ooc_scenes': 39, 'eligible_native_scenes': 32}}. Constant-oracle test scenes: 0/39; ties remain in the data and are excluded only when no oracle ordering exists.

Native/new/mixed denote pair subsets evaluated with a fixed scoring context, not separate isolated subset forwards. The original DrivoR diagnostic context contains all 577 candidates; GTRS uses its 8192-entry vocabulary plus the same 577. Only the fixed 201 oracle-independent IDs are labelled/selected for diagnostic ranking. Native-policy/CEM evaluations use their original within-model native anchors and CEM population; the context ablation explicitly checks the distinction.

## Baseline reproduction and interfaces

| Model | Actual coverage | Interface and interpretation |
|---|---|---|
| DrivoR v2 published TOAD checkpoint | Strict tensor load, portable synthetic CEM smoke, 157 real scenes, native/perturbed/CEM ranking, visual edits, backbone and scorer-depth heads, original TOAD | Arbitrary 8-pose trajectories; same original generator, fixed checkpoint/backbone |
| GTRS-Aug teacher | Strict full checkpoint load, 157 real scenes, common-bank OOC scoring and visual edits, decoder-prefix heads, portable CEM | Original combined-inference path with 8192-vocabulary context. Exact equivalence to TOAD Table V checkpoint remains unverified |
| SparseDriveV2 v2 90p3 | Strict checkpoint load, official CUDA ops built, 157 real native forwards and canonical native-oracle evaluation | Original scorer depends on selected path/velocity latent embeddings. No verified arbitrary-trajectory adapter; OOC comparison remains **blocked**, not failed |

The native generator and portable CEM implementation were not trained or modified. CEM uses 5 generations, 64 samples and 8 elites with matched seeds/initial anchors within each model; DrivoR uses its native 8×0.5s interface, GTRS its native 40×0.1s interface. CEM banks were originally driven by DrivoR; this adaptive sampling source is a comparative selection bias, so independent perturbations are retained and reported separately.

## Held-out ranking results

Values are mean [95% scene-bootstrap CI]. Accuracy is in percent; regret in PDMS points. Three head-training seeds are averaged within each scene. Paired log-bootstrap intervals are also saved; only three test logs limit generalization.

| Model / method | OOC pair accuracy | Native pair accuracy | Top-1 oracle regret |
|---|---:|---:|---:|
| drivor / original | 67.37 [61.01, 73.17] | 67.89 [60.07, 74.90] | 5.93 [3.87, 8.55] |
| drivor / critical_sharpen | 66.68 [60.35, 72.50] | 66.73 [58.74, 74.12] | 5.97 [3.74, 8.57] |
| drivor / d12_global_expanded | 69.95 [63.23, 75.62] | 85.49 [79.69, 90.38] | 19.59 [9.53, 31.58] |
| drivor / d12_random_expanded | 64.21 [58.37, 69.70] | 71.95 [64.98, 78.20] | 23.93 [13.06, 35.38] |
| drivor / d12_local_expanded | 67.23 [62.59, 71.66] | 74.88 [69.48, 79.53] | 11.51 [6.45, 17.46] |
| drivor / selected_expanded | 65.12 [60.39, 69.64] | 69.19 [63.54, 74.45] | 13.17 [6.66, 21.79] |
| drivor / drivor_decoder_d4_expanded | 81.86 [78.67, 85.10] | 85.54 [81.24, 89.45] | 5.65 [2.33, 10.75] |
| drivor / drivor_decoder_selected_expanded | 80.89 [76.99, 84.68] | 85.51 [81.00, 89.41] | 5.86 [2.52, 11.09] |
| gtrs / original | 72.02 [66.65, 77.36] | 58.27 [55.06, 61.91] | 4.83 [3.16, 6.68] |
| gtrs / critical_sharpen | 71.61 [66.27, 76.94] | 57.20 [53.74, 61.22] | 4.96 [3.24, 6.88] |
| gtrs / gtrs_d3_expanded | 81.85 [78.70, 84.77] | 76.56 [72.47, 80.54] | 9.80 [4.63, 16.02] |
| gtrs / gtrs_selected_expanded | 77.78 [73.02, 81.89] | 74.60 [69.99, 79.00] | 13.91 [6.01, 23.20] |

### Primary paired comparisons

| Comparison | OOC Δ pp, scene CI | OOC Δ pp, log CI | Native Δ pp | Regret Δ points |
|---|---:|---:|---:|---:|
| P1 corridor − global | -2.72 [-7.88, 3.64] | -2.72 [-9.40, 7.39] | -10.61 [-14.75, -6.01] | -8.07 [-18.25, 0.19] |
| P1 corridor − area/row-matched random | 3.02 [-0.04, 6.47] | 3.02 [-1.89, 6.87] | 2.93 [-1.87, 8.55] | -12.42 [-22.29, -3.51] |
| P2 selected backbone − full | -2.12 [-4.46, 0.33] | -2.12 [-3.57, -1.25] | -5.69 [-9.54, -2.67] | 1.66 [-4.48, 8.78] |
| P2 GTRS selected decoder − full | -4.07 [-8.54, -0.01] | -4.07 [-10.62, -0.20] | -1.96 [-3.70, -0.12] | 4.11 [0.29, 9.05] |
| P2 DrivoR selected decoder − full | -0.97 [-2.55, 0.53] | -0.97 [-4.33, 1.65] | -0.03 [-1.44, 1.52] | 0.21 [-0.64, 1.20] |

Minimum relevant effect was +2 pp OOC accuracy, no more than 1 pp native loss, and reduced regret. Non-significance is not falsification. A failure statement here applies to the tested method/data, not every possible visual intervention or truncation.

## Mechanism predictions

| Prediction | What was actually tested | Interpretation / limitation |
|---|---|---|
| P1 H1 decision-critical underrepresentation | Inference-only trajectory-corridor masks, row/area-matched controls; linear RGB and current object-center probes | Corridor is a geometric relevance proxy, not verified pair-specific causal evidence. Blur sensitivity measures functional use; RGB accessibility cannot establish loss of driving semantics |
| P1 H2 ranking generalization linked to evidence | Same candidate IDs/clean labels under visual edits, distance bins and per-scene errors | These are ablations/correlations, not valid scene-changing counterfactual labels. Novelty is measured, never inferred solely from OOC membership |
| P1 H3 intervention | Critical sharpening vs shifted/random/uniform sharpening; trained corridor vs matched random/global readouts | Additional head supervision is explicitly controlled. Empirical gains cannot be assigned to representation formation because backbone stayed frozen |
| P1 H4 fixed vs dynamic explanation | GTRS and DrivoR on common pairs and physical edits | Cross-model exploratory evidence only; architectures, camera crops, training data/objectives and score context differ. No controlled training-regime causality |
| P2 H1 information accessibility over depth | Same linear ridge probes at DrivoR blocks 3/6/9/12, ridge chosen on validation | Probe recoverability is capacity/target dependent and is not mutual information. No monotonic information-loss premise |
| P2 H2 specialization and H3 truncation | Matched full/intermediate heads, native-only and expanded supervision; selected depth fixed on validation | Full-depth controls receive exactly the same extra supervision. Test gains/CI are in the paired table above |
| P2 H4 larger late-layer degradation for fixed-vocabulary scorer | Matching scorer-decoder functional stages: GTRS 1/3,2/3,3/3 and DrivoR 1/4,2/4,3/4,4/4, identical TokenHead | Better aligned than backbone-vs-decoder comparison, still an uncontrolled cross-architecture test; precise interaction estimates are exploratory |

## Controlled fallback tests actually run

| Test | Controlled experiment | Status |
|---|---|---|
| F1 score composition | Same trained head: scalar output vs official PDMS recomposition of its component predictions; no additional supervision | Raw outputs, validation selection evidence and paired held-out deltas saved |
| F2 trajectory/ego shortcut | Matched-capacity zero-image head; same trained visual head under route/ego-matched different-log visual shuffling | Tests utilization of current-scene correspondence, not whether the encoder contains information |
| F3 complementary depths | Fixed 0.5 early+late pooled readout with same head/supervision/budget | Exploratory development hypothesis, then evaluated on held-out logs |
| F4 candidate-set interference | Frozen original scorer with fixed native64 references, independent64 matched references, and single-query ablation | Same trajectories/images/ego and labels. No optimizer or generator change. Diagnostic-bank context differs from ordinary 64-sample CEM, so downstream confirmation is required |

No result was forced positive. Fallback hypotheses were recorded from source/development failures before their held-out measurements. See hypothesis_log.md for errors and rejected explanations.

## Downstream CEM

| Method / test | Raw single-stage PDMS ×100 [scene CI] |
|---|---:|
| DrivoR/native | 92.22 [89.37, 94.58] |
| DrivoR/original TOAD | 92.43 [89.30, 95.11] |
| GTRS-Aug/native | 90.24 [83.72, 94.48] |
| GTRS-Aug/portable CEM | 90.30 [83.87, 94.69] |

Validation-passed online intervention gates: none. A proposal intervention that failed the predeclared validation gate was not promoted to a downstream success claim. Original DrivoR TOAD and the GTRS portable control were actually run; GTRS portable CEM is not a verified Table V reproduction.

## Measured interpretation and hypothesis decisions

**Proposal 1 is not established.** The corridor readout improves OOC accuracy over its area/row-matched random control by 3.02 [-0.04, 6.47] pp, with a scene CI that includes zero, and lowers regret. Against the global readout it does not improve OOC ranking and loses 10.61 pp native accuracy. This fails the joint success contract; it does not falsify every possible visual enhancement.

**Proposal 2 has no validated practical gain.** Expanded-supervision truncation is worse than matched full depth in both primary architectures. Native-only DrivoR also does not improve. Native-only GTRS has a small 0.53 [-2.20, 2.80] pp OOC gain and regret change 0.37 [-5.41, 6.54] points: **inconclusive**, not a verified benefit or a universal falsification.

| Training setting / comparison | OOC Δ pp [scene CI] | Native Δ pp | Regret Δ PDMS points |
|---|---:|---:|---:|
| P1 corridor − global | -2.72 [-7.88, 3.64] | -10.61 [-14.75, -6.01] | -8.07 [-18.25, 0.19] |
| P1 corridor − random | 3.02 [-0.04, 6.47] | 2.93 [-1.87, 8.55] | -12.42 [-22.29, -3.51] |
| P2 DrivoR backbone expanded | -2.12 [-4.46, 0.33] | -5.69 [-9.54, -2.67] | 1.66 [-4.48, 8.78] |
| P2 GTRS decoder expanded | -4.07 [-8.54, -0.01] | -1.96 [-3.70, -0.12] | 4.11 [0.29, 9.05] |
| P2 DrivoR backbone native-only | -5.65 [-12.39, 0.31] | -0.59 [-8.10, 5.72] | 6.72 [-1.97, 15.93] |
| P2 GTRS decoder native-only | 0.53 [-2.20, 2.80] | 3.35 [0.55, 6.06] | 0.37 [-5.41, 6.54] |

Hypotheses are distinguished from method outcomes:

- **P1 H1 (underrepresentation): not supported by these probes; causal claim untested.** Critical-corridor blur hurts OOC accuracy relative to shifted blur by -5.66 [-8.52, -2.86] pp for DrivoR and -10.99 [-16.67, -5.52] pp for GTRS. The scorers therefore functionally use this visual proxy. Regions are not verified pair-specific decision-critical objects, so this is not a causal refutation of all underrepresentation.
- **P1 H2 (visual deficit explains ranking beyond novelty): untested causally.** Margin/flip/error associations and native-distance bins were measured, but no controlled mediation or complete novelty/margin-matched causal experiment was performed.
- **P1 H3 (intervention): joint success contract not met.** Critical sharpening changes OOC accuracy by -0.69 [-1.30, -0.15] pp for DrivoR and -0.42 [-0.89, 0.02] pp for GTRS. The trained local-vs-random signal is preliminary and does not dominate the global/original controls.
- **P1 H4 (dynamic regime retains/uses more critical evidence): not supported; not a controlled regime test.** The exact shared-OOC-pair DrivoR−GTRS contrast is -0.90 [-6.62, 4.11] pp. The expected fixed-model ranking failure/positive dynamic advantage is not reproduced clearly on this subset. GTRS also responds strongly to critical visual ablation. Architecture/data/objective/camera/context confounds remain.
- **P2 H1 (layer-wise accessibility): target-dependent, not generic forgetting.** Final-minus-early RGB probe MSE is 0.11 [0.10, 0.13], so RGB reconstruction is easier earlier. Final-minus-early object-center AP is 0.08 [0.04, 0.13], so this semantic proxy is more accessible at the final depth. RGB recovery alone does not explain ranking.
- **P2 H2/H3 (specialization/truncation): no support for a useful intermediate optimum under the controlled expanded setting.** Full-depth matched heads generally rank better. This does not identify which pretrained objective formed those representations.
- **P2 H4 (larger truncation benefit for fixed vocabulary): not supported.** On exact common OOC pairs, fixed-minus-dynamic selected-truncation gain is -6.86 [-13.91, -0.85] pp by scene bootstrap, but -6.86 [-17.70, 2.88] pp by log bootstrap. Only three test logs and uncontrolled architectures prevent a causal regime conclusion.

## Actual fallback outcomes

| Controlled fallback | OOC change pp [scene CI] | Regret change points [scene CI] | Decision |
|---|---:|---:|---|
| F1 component recomposition vs same global head | -1.18 [-2.84, 0.55] | -1.62 [-4.71, 1.00] | No clear improvement; the hand recomposition does not solve selection errors |
| F2 visual global head − trajectory/ego-only head | -2.94 [-5.12, -0.53] | -12.74 [-22.19, -4.55] | Image-free priors explain much bulk ordering, while visual input lowers regret |
| F2 original scorer with shuffled scene − original | -20.14 [-28.68, -11.79] | 24.15 [12.80, 36.66] | Large degradation: original scorer uses current-scene evidence; generic image-ignorance shortcut is contradicted |
| F3 fixed early+late mean − final local head | -2.97 [-5.07, -0.73] | 5.40 [-0.91, 13.27] | This matched combination fails; does not exclude all multilevel readouts |
| F4 native-reference context − common context | -0.41 [-1.26, 0.40] | -0.32 [-1.14, 0.16] | Set dependence exists, but this fixed-reference method does not achieve a +2 pp practical gain |

## Strongest next proposal — not validated here

**Keep the full trajectory-conditioned representation and focus supervision on top-1 failures.** The new matched full DrivoR decoder head reaches 81.86% held-out OOC pair accuracy versus 67.37% for the original scorer; that is a supervision/readout result, not evidence for truncation. It failed the predeclared validation regret gate, so it was not promoted to an online success after seeing favorable test numbers.

Post-hoc component inspection supports prioritizing rare selection failures: the global visual head chooses a trajectory with a zero multiplicative metric in 16.24% of held-out scene/seed averages, versus 0.00% for the original scorer. The trajectory-only head has 30.77%. These are **descriptive oracle-component violations**, not real-world safety rates.

A falsifiable follow-up is to compare the same full-depth frozen-feature head under uniform ranking supervision versus top-K/hard-negative supervision emphasizing zero-multiplier candidates. Keep architecture, supervision count, generator and CEM fixed. Select on validation and confirm on fresh logs; require reduced regret and no OOC/native ranking loss. The current component-recomposition negative result argues against claiming that a simple score formula already solves the issue. This follow-up was not fitted or validated on the opened test set.

## Additional baseline and audit results

- DrivoR CEM−native paired single-stage PDMS change: 0.22 [-1.02, 1.60] points (scene CI), 0.22 [-0.57, 2.99] (log CI).
- GTRS-Aug CEM−native paired single-stage PDMS change: 0.06 [-1.50, 1.50] points (scene CI), 0.06 [-0.14, 0.72] (log CI).
- SparseDriveV2 canonical native evaluation: 93.76 [91.25, 95.82] raw single-stage PDMS points; native pair accuracy 78.59 [73.70, 83.26]%. Its OOC original-scorer test remains blocked by the path/velocity latent interface.
- Final integrity audit passed: 157 scenes; 31,557 canonical labels; 90,589 shared candidate records; 72 trained heads; matched capacities 129,801 parameters for patch heads and 46,729 for decoder TokenHeads; score-component reconstruction max absolute error 3.05e-5. Full audit: metrics/final_audit.json.
- Native/OOC oracle margins differ; the GTRS top64 native subset is not a diversity- or margin-matched sample of its full 8192 vocabulary. Do not infer training-regime causality from a native/OOC gap.

## Artifacts and reproducibility

- protocol.md: immutable splits, thresholds, target/evaluator and throughput addenda recorded before held-out ranking inspection.
- environment.txt, commands.log, configs/: exact repository revisions, checkpoint hashes, dependencies, seeds, selected epochs/depths and actual commands.
- candidate_bank/: full shared trajectories, stable IDs, origins/generations, native distances, relaxed feasibility flags, frozen features. Unlabelled candidates are explicitly NaN in oracle files.
- metrics/, cross_bank/, predictions/: oracle components, raw model components/scores, region/context edits, per-scene metrics and 2000-replicate paired scene/log CIs.
- checkpoints/: matched frozen-feature heads and their validation-selected configs.
- downstream/: actual CEM selected trajectories, generation traces and independently evaluated oracle outputs.
- figures/: masks, distance bins, visual intervention effects, depth curves, probes, fixed/dynamic common-pair controls, fallbacks and downstream CEM.

Reproduce the final cycle from the project root with `source experiments/env.sh`, then `"$PY" experiments/v2_canonical.py`, the v2 launcher scripts, `"$PY" experiments/evaluate_study.py`, and `"$PY" experiments/report_study.py`. Full commands and error logs are retained. Dataset/checkpoint downloads are in the fetch scripts and runbook.

## Remaining limitations and next decision

Primary limitations: 39 held-out development scenes from only 3 logs; pretrained-training overlap is possible; top64 GTRS native subset; DrivoR-driven adaptive candidates; raw unfiltered local v2 target instead of full two-stage EPDMS; SparseDrive arbitrary-scoring interface blocked; no backbone retraining or controlled fixed/dynamic training-regime experiment. These limit causal and benchmark claims.

No intervention passed the predeclared validation gate; no learned-intervention downstream benefit is claimed. The concrete next hypothesis above follows the measured ranking/regret mismatch and requires fresh-log confirmation. The original visual-loss and truncation mechanisms should not be treated as established.

![Visual interventions](figures/visual_interventions.png)
![Matched depth curves](figures/layerwise_ranking.png)
![Common OOC pairs](figures/fixed_dynamic_common_pairs.png)
![Downstream CEM](figures/downstream_cem.png)

![Selected-component failure diagnosis](figures/selection_component_failures.png)
