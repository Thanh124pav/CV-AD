"""Non-MLP classical machine-learning classifiers for patch-action prediction."""

from __future__ import annotations

from typing import Dict

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_non_mlp_classifiers(seed: int = 42) -> Dict[str, object]:
    """Return a suite of non-MLP scikit-learn classifiers with class balancing."""
    return {
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=8,
            learning_rate=0.05,
            min_samples_leaf=30,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=18,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]),
    }
