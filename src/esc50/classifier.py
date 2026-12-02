"""A linear classifier stored as plain numpy arrays (no pickle), so loading it can never execute code."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def export_linear_model(pipeline, labels: List[str], path: str) -> None:
    """Save a fitted StandardScaler + LogisticRegression pipeline as an .npz of arrays."""
    scaler, clf = pipeline.steps[0][1], pipeline.steps[-1][1]
    np.savez(path, mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_,
             intercept=clf.intercept_, labels=np.array(labels, dtype=str))


class LinearSoundClassifier:
    def __init__(self, mean, scale, coef, intercept, labels):
        self.mean, self.scale = np.asarray(mean), np.asarray(scale)
        self.coef, self.intercept = np.asarray(coef), np.asarray(intercept)
        self.labels = [str(x) for x in labels]
        if self.coef.shape != (len(self.labels), self.mean.shape[0]):
            raise ValueError("inconsistent model arrays")

    @classmethod
    def load(cls, path: str) -> "LinearSoundClassifier":
        d = np.load(path, allow_pickle=False)
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"], d["labels"])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        z = ((X - self.mean) / self.scale) @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def top_k(self, x: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        p = self.predict_proba(x)[0]
        idx = np.argsort(p)[::-1][:k]
        return [(self.labels[i], float(p[i])) for i in idx]
