"""Light tests (numpy only): pooling, the pickle-free classifier format and the fold protocol."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from esc50.classifier import LinearSoundClassifier  # noqa: E402
from esc50.features import pool_embeddings  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_pooling_is_mean_then_max():
    frames = np.array([[0.0, 2.0], [2.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(pool_embeddings(frames), [1.0, 1.0, 2.0, 2.0])


@pytest.mark.parametrize("bad", [np.zeros((0, 4)), np.zeros(4)])
def test_pooling_rejects_empty_or_1d(bad):
    with pytest.raises(ValueError):
        pool_embeddings(bad)


def _toy():
    mean, scale = np.zeros(3), np.ones(3)
    coef = np.array([[5.0, 0, 0], [0, 5.0, 0]])
    return LinearSoundClassifier(mean, scale, coef, np.zeros(2), ["dog", "rain"])


def test_classifier_probabilities_and_ranking():
    clf = _toy()
    p = clf.predict_proba(np.array([[1.0, 0, 0], [0, 1.0, 0]]))
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert clf.top_k(np.array([1.0, 0, 0]), k=2)[0][0] == "dog"
    assert clf.top_k(np.array([0, 1.0, 0]), k=1)[0][0] == "rain"


def test_classifier_roundtrip_without_pickle(tmp_path):
    clf = _toy()
    path = tmp_path / "m.npz"
    np.savez(path, mean=clf.mean, scale=clf.scale, coef=clf.coef, intercept=clf.intercept,
             labels=np.array(clf.labels, dtype=str))
    loaded = LinearSoundClassifier.load(str(path))  # allow_pickle=False inside
    np.testing.assert_allclose(loaded.predict_proba(np.ones(3)), clf.predict_proba(np.ones(3)))


def test_inconsistent_arrays_rejected():
    with pytest.raises(ValueError):
        LinearSoundClassifier(np.zeros(3), np.ones(3), np.zeros((2, 4)), np.zeros(2), ["a", "b"])


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "models", "yamnet_logreg.npz")), reason="model not built")
def test_shipped_model_shape():
    clf = LinearSoundClassifier.load(os.path.join(ROOT, "models", "yamnet_logreg.npz"))
    assert clf.coef.shape == (50, 2048) and len(set(clf.labels)) == 50


def test_official_folds_are_disjoint_and_balanced():
    pd = pytest.importorskip("pandas")
    meta_path = os.path.join(ROOT, "data", "meta", "esc50.csv")
    if not os.path.exists(meta_path):
        pytest.skip("dataset metadata not downloaded")
    meta = pd.read_csv(meta_path)
    assert len(meta) == 2000 and sorted(meta.fold.unique()) == [1, 2, 3, 4, 5]
    assert (meta.groupby("fold").size() == 400).all()
    assert (meta.groupby(["fold", "target"]).size() == 8).all()  # 8 clips per class per fold
    # Clips cut from the same source recording with the same label must never span two folds,
    # otherwise near-identical audio would sit in both train and test. (Checked: 4 of 1,524
    # source files do appear in two folds, but always under different classes.)
    assert (meta.groupby(["src_file", "target"]).fold.nunique() == 1).all()
