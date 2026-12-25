"""Unit and synthetic failure-mode verification tests for CEM-aligned proxy metrics.

Explicitly constructs 4 controlled scenarios where legacy fixed-bank metrics
(pairwise quality accuracy / bank top-1) IMPROVE while simulated CEM FAILS,
verifying that `cem_gap_metrics.py` detects every hidden failure mechanism:

  1. Hidden Invalid Tail Spike (quality_ooc_acc ↑, yet invalid OOC enters top-8 elites)
  2. Multi-Modal Elite Splitting / Centroid Collapse (individual elites valid, mean collides)
  3. Score-Scale / Comfort-Weight Distortion (rank order improved, flatter std flips comfort-adj top-1)
  4. Metric Predictiveness Audit (identifies legacy false-optimism traps vs. CEM-aligned predictors)
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.cv_algorithms.cem_gap_metrics import (
    compute_cem_aligned_bank_metrics,
    compute_long_term_rollout_metrics,
    compute_scene_decision_entropy,
    evaluate_cross_model_metric_alignment,
    evaluate_metric_predictiveness,
    summarize_cem_trace_iterations,
)


def _make_straight_trajs(lat_offsets: np.ndarray, horizon: int = 8) -> np.ndarray:
    """Create simple forward trajectories with distinct lateral offsets."""
    t = np.linspace(1.0, 8.0, horizon)[None, :]  # (1, T)
    x = np.broadcast_to(t * 2.5, (len(lat_offsets), horizon))
    y = lat_offsets[:, None] * (t / horizon)
    heading = np.arctan2(np.gradient(y, axis=1), np.gradient(x, axis=1))
    return np.stack([x, y, heading], axis=-1).astype(np.float32)


class TestCemGapMetrics(unittest.TestCase):
    def test_hidden_invalid_tail_spike_blind_to_quality_ooc(self) -> None:
        """Legacy quality_ooc_acc ignores invalid trajectories; CEM-aligned metrics catch them."""
        rng = np.random.default_rng(7)
        n = 120
        sources = np.array(["native"] * 32 + ["cem"] * (n - 32))
        oracle = np.linspace(0.25, 0.95, n)
        comp = np.ones((n, 8), dtype=np.float64)
        # Mark 12 OOC candidates as invalid (collision -> oracle=0)
        inv_ids = np.arange(32, 44)
        comp[inv_ids, 0] = 0.0
        oracle[inv_ids] = 0.0

        trajs = _make_straight_trajs(rng.normal(0.0, 1.5, size=n))

        # Clean scorer: noisy on valid OOC, but accurately scores all invalid candidates very low
        clean_scores = oracle + rng.normal(0.0, 0.14, size=n)
        clean_scores[inv_ids] = -1.5

        # Modified scorer: MUCH better pairwise ranking on valid OOC,
        # BUT hallucinates high scores on 4 invalid OOC candidates (just below top-1)
        mod_scores = oracle + rng.normal(0.0, 0.03, size=n)
        mod_scores[inv_ids[:4]] = float(mod_scores.max()) - 0.01  # sneaks into top-8 elites!
        mod_scores[inv_ids[4:]] = -1.0

        m_clean = compute_cem_aligned_bank_metrics(clean_scores, oracle, comp, sources, trajectories_np=trajs)
        m_mod = compute_cem_aligned_bank_metrics(
            mod_scores, oracle, comp, sources, trajectories_np=trajs, clean_scores_np=clean_scores
        )

        # Legacy quality_ooc_acc IMPROVES strongly (blind to invalid!)
        self.assertGreater(m_mod["quality_ooc_acc"], m_clean["quality_ooc_acc"] + 0.05)
        # Bank top-1 is still valid (0% invalid) because the 4 invalid spikes sit at ranks 2..5
        self.assertEqual(m_mod["top1_invalid_rate"], 0.0)
        # Yet CEM-aligned elite_top8_invalid_rate & invalid_ooc_z_inflation CATCH the poison!
        self.assertGreater(m_mod["elite_top8_invalid_rate"], m_clean["elite_top8_invalid_rate"] + 0.3)
        self.assertGreater(m_mod["invalid_ooc_z_inflation"], 0.5)
        self.assertLess(m_mod["top1_valid_safety_margin"], m_clean["top1_valid_safety_margin"])

    def test_multimodal_elite_splitting_centroid_collapse(self) -> None:
        """Elites split left (+3m) and right (-3m) around a center obstacle (0m) -> centroid collides."""
        n = 80
        sources = np.array(["native"] * 20 + ["cem"] * 60)
        # Put trajectories across lateral offsets [-4, +4]
        lats = np.linspace(-4.0, 4.0, n)
        trajs = _make_straight_trajs(lats)

        # Center corridor (|lat| < 1.0) is an obstacle -> collision (oracle=0)
        oracle = np.where(np.abs(lats) < 1.0, 0.0, 0.85 - 0.05 * np.abs(np.abs(lats) - 2.8))
        comp = np.ones((n, 8), dtype=np.float64)
        comp[np.abs(lats) < 1.0, 0] = 0.0

        # Clean scorer: unimodal elites concentrated around +2.8m (centroid is safe at +2.8m)
        clean_scores = 1.0 - 0.3 * np.abs(lats - 2.8)
        # Modified scorer: symmetric bimodal peaks at -2.8m and +2.8m -> top-8 elites split 4 left / 4 right!
        mod_scores = 1.0 - 0.3 * np.abs(np.abs(lats) - 2.8)

        m_clean = compute_cem_aligned_bank_metrics(clean_scores, oracle, comp, sources, trajectories_np=trajs)
        m_mod = compute_cem_aligned_bank_metrics(
            mod_scores, oracle, comp, sources, trajectories_np=trajs, clean_scores_np=clean_scores
        )

        # Both have high individual elite PDMS, but mod's centroid lands on the obstacle (0 PDMS)!
        self.assertGreater(m_mod["elite_top8_mean_pdms"], 80.0)
        self.assertEqual(m_mod["elite_centroid_nn_invalid"], 1.0)
        self.assertEqual(m_clean["elite_centroid_nn_invalid"], 0.0)
        self.assertGreater(m_mod["elite_centroid_collapse_gap"], 75.0)
        self.assertGreater(m_mod["elite_spatial_dispersion_m"], m_clean["elite_spatial_dispersion_m"] * 2.0)

    def test_score_scale_compression_comfort_weight_distortion(self) -> None:
        """Flattening score spread leaves raw argmax intact while flipping comfort-adjusted top-1."""
        n = 60
        sources = np.array(["native"] * 20 + ["cem"] * 40)
        oracle = np.linspace(0.5, 0.95, n)
        comp = np.ones((n, 8), dtype=np.float64)
        # Realistic progress-vs-comfort trade-off: higher-PDMS assertive trajectories incur higher comfort cost
        comfort_costs = np.linspace(0.0, 8.0, n, dtype=np.float64)

        # Clean scorer has wide score spread (0..6) -> high PDMS easily overcomes 0.05 * 8 = 0.40 penalty
        clean_scores = np.linspace(0.0, 6.0, n)
        # Compressed scorer has IDENTICAL ranking, but spread shrunk 25x (0..0.24) -> comfort_weight=0.05 dominates!
        compressed_scores = clean_scores * 0.04

        m_clean = compute_cem_aligned_bank_metrics(
            clean_scores, oracle, comp, sources, comfort_costs_np=comfort_costs
        )
        m_comp = compute_cem_aligned_bank_metrics(
            compressed_scores, oracle, comp, sources, comfort_costs_np=comfort_costs, clean_scores_np=clean_scores
        )

        # Raw top-1 & ranking are IDENTICAL (scale-invariant)
        self.assertAlmostEqual(m_comp["selected_oracle_pdms"], m_clean["selected_oracle_pdms"], places=6)
        self.assertAlmostEqual(m_comp["quality_ooc_acc"], m_clean["quality_ooc_acc"], places=6)
        # Comfort-adjusted top-1 DROPS sharply under scale compression!
        self.assertLess(m_comp["comfort_adj_top1_pdms"], m_clean["comfort_adj_top1_pdms"] - 20.0)
        self.assertLess(m_comp["score_std_ratio_vs_clean"], 0.1)

    def test_metric_predictiveness_detects_false_optimism_trap(self) -> None:
        """Verify evaluate_metric_predictiveness ranks CEM-aligned metrics above falsely optimistic legacy ones."""
        rng = np.random.default_rng(123)
        n_scenes = 50
        # True E2E CEM delta is slightly negative on average and driven by elite invalid leakage
        elite_inv_delta = rng.choice([0.0, 0.125, 0.25, 0.375], size=n_scenes, p=[0.4, 0.25, 0.2, 0.15])
        e2e_delta_pdms = 0.5 - 25.0 * elite_inv_delta + rng.normal(0.0, 1.5, size=n_scenes)
        e2e_delta_inv = (elite_inv_delta >= 0.25).astype(float) * 0.33

        delta_rows = []
        for i in range(n_scenes):
            delta_rows.append(
                {
                    # Legacy quality_ooc_acc is always positive (+0.03) and uncorrelated with E2E!
                    "quality_ooc_acc": float(0.03 + rng.normal(0.0, 0.01)),
                    # CEM-aligned elite8_invalid_rate directly tracks E2E collapse
                    "elite_top8_invalid_rate": float(elite_inv_delta[i]),
                    "elite_top8_mean_pdms": float(-18.0 * elite_inv_delta[i] + rng.normal(0.0, 1.0)),
                }
            )

        ranking = evaluate_metric_predictiveness(delta_rows, e2e_delta_pdms, e2e_delta_inv)
        by_name = {r["metric"]: r for r in ranking}

        self.assertTrue(by_name["quality_ooc_acc"]["false_optimism_trap"])
        self.assertGreater(by_name["elite_top8_invalid_rate"]["spearman_vs_e2e_pdms"], 0.70)
        self.assertGreater(by_name["elite_top8_invalid_rate"]["regression_flag_auroc"], 0.80)
        self.assertLess(abs(by_name["quality_ooc_acc"]["spearman_vs_e2e_pdms"]), 0.35)

    def test_summarize_cem_trace_iterations(self) -> None:
        records = [
            {
                "iter": 1,
                "elite_pred_mean": 0.80,
                "elite_oracle_mean": 88.0,
                "elite_invalid_rate": 0.0,
                "centroid_oracle_pdms": 87.5,
                "centroid_invalid": 0.0,
                "centroid_collapse_gap": 0.5,
                "elite_dispersion_m": 0.8,
                "elite_native_dist_m": 0.5,
            },
            {
                "iter": 5,
                "elite_pred_mean": 0.92,
                "elite_oracle_mean": 81.0,
                "elite_invalid_rate": 0.125,
                "centroid_oracle_pdms": 72.0,
                "centroid_invalid": 0.25,
                "centroid_collapse_gap": 9.0,
                "elite_dispersion_m": 2.4,
                "elite_native_dist_m": 2.1,
            },
        ]
        summary = summarize_cem_trace_iterations(records)
        self.assertEqual([int(r["iter"]) for r in summary], [1, 5])
        self.assertGreater(summary[1]["elite_pred_mean"], summary[0]["elite_pred_mean"])
        self.assertLess(summary[1]["elite_oracle_mean"], summary[0]["elite_oracle_mean"])
        self.assertTrue(math.isfinite(summary[1]["centroid_collapse_gap"]))

    def test_scene_decision_entropy_and_diverse_branching(self) -> None:
        """High-uncertainty multimodal scene has higher composite entropy than unimodal easy scene."""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/patch_actions_cv"))
        from mine_entropy_failure_modes import select_diverse_topk_branches

        # Easy unimodal scene: one dominant trajectory, all top-8 clustered at y=0
        easy_lats = np.linspace(-0.2, 0.2, 32)
        easy_tr = _make_straight_trajs(easy_lats)
        easy_s = np.zeros(32)
        easy_s[16] = 10.0

        # Ambiguous multimodal scene: flat scores across conflicting left (-3m) and right (+3m) paths
        hard_lats = np.linspace(-3.5, 3.5, 32)
        hard_tr = _make_straight_trajs(hard_lats)
        hard_s_orig = np.where(np.abs(hard_lats) > 2.5, 1.0, 0.2)
        hard_s_meth = np.where(hard_lats < -2.0, 1.5, np.where(hard_lats > 2.0, 0.3, 0.1))

        ent_easy = compute_scene_decision_entropy(easy_s, easy_tr, easy_s)
        ent_hard = compute_scene_decision_entropy(hard_s_orig, hard_tr, hard_s_meth)
        self.assertGreater(ent_hard["composite_entropy"], ent_easy["composite_entropy"] + 0.3)
        self.assertGreater(ent_hard["disagreement_jsd"], 0.01)

        picked, tags = select_diverse_topk_branches(hard_s_orig, hard_s_meth, hard_tr, k=4, min_l2_m=0.75)
        self.assertEqual(len(picked), 4)
        self.assertEqual(len(set(picked)), 4)
        # Ensure branches actually span distinct lateral modes (left and right!)
        picked_lats = hard_lats[picked]
        self.assertGreater(float(np.ptp(picked_lats)), 4.0)

    def test_long_term_rollout_metrics_catch_branch_inversion(self) -> None:
        """Verify long-term pairwise ranking and long-term top-1 regret capture inversions."""
        # Scorer ranks branch 0 highest, branch 3 lowest — exact inverse of long-term rollout PDMS!
        branch_scores = np.array([1.2, 0.9, 0.5, 0.1])
        branch_lt_pdms = np.array([45.0, 72.0, 88.0, 94.0])
        branch_lt_valid = np.array([0.0, 1.0, 1.0, 1.0])

        m = compute_long_term_rollout_metrics(branch_scores, branch_lt_pdms, branch_lt_valid)
        self.assertAlmostEqual(m["long_term_pairwise_ranking"], 0.0, places=6)
        self.assertAlmostEqual(m["branch_inversion_rate"], 1.0, places=6)
        self.assertAlmostEqual(m["long_term_top1_regret"], 49.0, places=6)
        self.assertAlmostEqual(m["long_term_survival_rate"], 0.0, places=6)

    def test_cross_model_metric_alignment_and_selection_regret(self) -> None:
        """Legacy ranking metric triggers Goodhart selection regret; CEM-aligned metric achieves 0 regret."""
        # Simulate alpha sweep where pushing legacy quality_ooc_acc too hard hurts E2E PDMS
        models = [
            {
                "name": "original",
                "e2e_pdms": 88.66,
                "e2e_invalid_pct": 3.78,
                "proxy_metrics": {
                    "quality_ooc_acc": 0.590,
                    "elite_top8_invalid_rate": 0.040,
                    "safety_penalized_elite8_utility": 84.0,
                    "long_term_top1_regret": 4.2,
                },
            },
            {
                "name": "gbdt_cem_safe_a0p2",
                "e2e_pdms": 89.40,
                "e2e_invalid_pct": 3.10,
                "proxy_metrics": {
                    "quality_ooc_acc": 0.605,
                    "elite_top8_invalid_rate": 0.025,
                    "safety_penalized_elite8_utility": 87.5,
                    "long_term_top1_regret": 2.4,
                },
            },
            {
                "name": "gbdt_rank_a0p5",
                "e2e_pdms": 88.10,
                "e2e_invalid_pct": 5.20,
                "proxy_metrics": {
                    "quality_ooc_acc": 0.625,
                    "elite_top8_invalid_rate": 0.075,
                    "safety_penalized_elite8_utility": 80.0,
                    "long_term_top1_regret": 6.1,
                },
            },
            {
                "name": "gbdt_rank_a1p0",
                "e2e_pdms": 86.20,
                "e2e_invalid_pct": 8.40,
                "proxy_metrics": {
                    "quality_ooc_acc": 0.640,  # highest legacy ranking, WORST E2E!
                    "elite_top8_invalid_rate": 0.130,
                    "safety_penalized_elite8_utility": 72.0,
                    "long_term_top1_regret": 9.8,
                },
            },
        ]
        res = evaluate_cross_model_metric_alignment(models)
        by_m = {r["metric"]: r for r in res}

        # Legacy quality_ooc_acc picks the worst model (Goodhart trap!)
        self.assertEqual(by_m["quality_ooc_acc"]["selected_model"], "gbdt_rank_a1p0")
        self.assertGreater(by_m["quality_ooc_acc"]["selection_regret_e2e_pdms"], 3.0)
        self.assertTrue(by_m["quality_ooc_acc"]["goodhart_inversion"])

        # CEM-aligned & long-term metrics pick the TRUE best E2E model with 0.0 regret!
        for good_m in ("safety_penalized_elite8_utility", "elite_top8_invalid_rate", "long_term_top1_regret"):
            self.assertEqual(by_m[good_m]["selected_model"], "gbdt_cem_safe_a0p2")
            self.assertAlmostEqual(by_m[good_m]["selection_regret_e2e_pdms"], 0.0, places=6)
            self.assertFalse(by_m[good_m]["goodhart_inversion"])
            self.assertGreater(by_m[good_m]["cross_model_spearman"], 0.9)


if __name__ == "__main__":
    unittest.main()
