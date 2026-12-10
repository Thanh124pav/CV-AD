# Spatially preserved gradient controls
All modes use identical real-trajectory windows with past and current patch features available. Future pixels remain targets only. Same head capacity across modes; zero mode sees camera/position/plan/time only. Depth3 vs12 tests recoverability without global pooling.
Phase/depth/mode | seeds | current spatial MAE | zero baseline MAE | future It RMSE | zero-change RMSE | active temporal sign accuracy | moving-ROI It RMSE
---|---:|---:|---:|---:|---:|---:|---:
full/3/current | 3 | 0.00999 | 0.01764 | 0.20550 | 0.20644 | 0.544 | 0.18449
full/3/cv_history | 3 | 0.00583 | 0.01764 | 0.20649 | 0.20644 | 0.543 | 0.18527
full/3/history | 3 | 0.01019 | 0.01764 | 0.20744 | 0.20644 | 0.540 | 0.18615
full/3/zero | 3 | 0.01807 | 0.01764 | 0.20647 | 0.20644 | 0.500 | 0.18535
full/12/current | 3 | 0.01609 | 0.01764 | 0.20583 | 0.20644 | 0.529 | 0.18470
full/12/cv_history | 3 | 0.00748 | 0.01764 | 0.20803 | 0.20644 | 0.528 | 0.18615
full/12/history | 3 | 0.01627 | 0.01764 | 0.20594 | 0.20644 | 0.529 | 0.18448
full/12/zero | 3 | 0.01807 | 0.01764 | 0.20647 | 0.20644 | 0.500 | 0.18535

Exploratory forecast-error vs ranking-regret correlations:
{
  "full_d3_current": {
    "scenes": 39,
    "spearman": 0.09006800912063433,
    "note": "Exploratory association: logged-plan gradient error versus no-aux ranking regret across candidate sets. No causal interpretation."
  },
  "full_d3_history": {
    "scenes": 39,
    "spearman": 0.10085799760292974,
    "note": "Exploratory association: logged-plan gradient error versus no-aux ranking regret across candidate sets. No causal interpretation."
  },
  "full_d3_cv_history": {
    "scenes": 39,
    "spearman": 0.09597410807936445,
    "note": "Exploratory association: logged-plan gradient error versus no-aux ranking regret across candidate sets. No causal interpretation."
  },
  "full_d12_current": {
    "scenes": 39,
    "spearman": 0.09006800912063433,
    "note": "Exploratory association: logged-plan gradient error versus no-aux ranking regret across candidate sets. No causal interpretation."
  },
  "full_d12_history": {
    "scenes": 39,
    "spearman": 0.09563337160097615,
    "note": "Exploratory association: logged-plan gradient error versus no-aux ranking regret across candidate sets. No causal interpretation."
  },
  "full_d12_cv_history": {
    "scenes": 39,
    "spearman": 0.10574188712649503,
    "note": "Exploratory association: logged-plan gradient error versus no-aux ranking regret across candidate sets. No causal interpretation."
  }
}

A failure of global pooling is not evidence that dense backbone features lack image gradients. Current-image reconstruction is a positive control, not future forecasting. Raw image derivatives contain ego motion, moving objects and illumination. Motion cues and moving-object ROI diagnostics are explicit.
