# Patch-Actions CV Workspace (`experiments/patch_actions_cv/`)

Dedicated workspace for developing and evaluating computer-vision techniques and classical ML models on the W&B dataset artifact `hust_edu_vn/cv-ad-visual-interactions/cv-ad-a-image-patch-actions:v2`.

## Where to Put Your Code (Lightning-Hydra-Template)

- **Reusable CV feature extractors & models**: [`src/cv_algorithms/`](../../src/cv_algorithms/)
  - `features.py` — classical CV patch & camera context descriptors (sharpness/Laplacian, Sobel edges, contrast, FFT high-frequency energy, HSV/RGB stats, spatial geometry).
  - `classifiers.py` — non-MLP scikit-learn classifiers (`HistGradientBoostingClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `LogisticRegression`).
- **Hydra configs**: [`configs/data/patch_actions.yaml`](../../configs/data/patch_actions.yaml) and [`configs/experiment/patch_actions/`](../../configs/experiment/patch_actions/)
- **Runnable experiment scripts**: [`experiments/patch_actions_cv/`](./)
  - `download_dataset.py` — downloads `cv-ad-a-image-patch-actions:v2` from W&B using `WANDB_API_KEY` from `.env`.
  - `train_cv_classifiers.py` — extracts CV features and trains/evaluates non-MLP ML classifiers on train/val splits.
- **Downloaded dataset**: `data/cv_ad_a_image_patch_actions_v2/` (gitignored).
