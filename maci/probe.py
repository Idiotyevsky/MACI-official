"""L1-logistic (Lasso) conflict detector used by MACI."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0], probabilities, [1.0])))
    scores = [
        f1_score(labels, probabilities >= threshold, zero_division=0) for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


@dataclass
class ConflictProbe:
    model: Pipeline
    threshold: float
    head_names: list[str]
    aggregation: str = "mean"
    validation_metrics: dict[str, float] | None = None

    def predict_proba(self, feature: np.ndarray) -> float:
        return float(self.model.predict_proba(np.asarray(feature).reshape(1, -1))[0, 1])

    def predicts_conflict(self, feature: np.ndarray) -> bool:
        return self.predict_proba(feature) >= self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: str | Path) -> "ConflictProbe":
        with Path(path).open("rb") as handle:
            value = pickle.load(handle)
        if not isinstance(value, cls):
            raise TypeError(f"{path} is not a ConflictProbe artifact")
        return value


def train_lasso_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    *,
    head_names: list[str],
    aggregation: str = "mean",
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    folds: int = 5,
    seed: int = 0,
) -> ConflictProbe:
    """Select L1 regularization by train-only CV and threshold by validation F1."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    best_c, best_auc = c_grid[0], float("-inf")
    for c_value in c_grid:
        aucs = []
        for fit_idx, score_idx in splitter.split(train_x, train_y):
            candidate = Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            penalty="l1",
                            solver="liblinear",
                            C=c_value,
                            random_state=seed,
                            max_iter=2000,
                        ),
                    ),
                ]
            )
            candidate.fit(train_x[fit_idx], train_y[fit_idx])
            aucs.append(
                roc_auc_score(train_y[score_idx], candidate.predict_proba(train_x[score_idx])[:, 1])
            )
        mean_auc = float(np.mean(aucs))
        if mean_auc > best_auc:
            best_c, best_auc = c_value, mean_auc
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    penalty="l1", solver="liblinear", C=best_c, random_state=seed, max_iter=2000
                ),
            ),
        ]
    )
    model.fit(train_x, train_y)
    probability = model.predict_proba(val_x)[:, 1]
    threshold = best_f1_threshold(val_y, probability)
    metrics = {
        "cv_auroc": best_auc,
        "val_auroc": float(roc_auc_score(val_y, probability)),
        "val_f1": float(f1_score(val_y, probability >= threshold)),
        "best_c": float(best_c),
    }
    return ConflictProbe(model, threshold, head_names, aggregation, metrics)
