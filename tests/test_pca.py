"""Tests for PCA."""

import numpy as np
import pytest
from sklearn.decomposition import PCA as SklearnPCA

from kothari_ml._validation import NotFittedError
from kothari_ml.decomposition import PCA

RNG = np.random.default_rng(0)
DATA = RNG.normal(size=(200, 5)) @ RNG.normal(size=(5, 5))


def test_points_on_a_line_need_one_component():
    # Every point lies on y = 2x, so one direction explains all the variance.
    x = np.linspace(-3, 3, 50)
    model = PCA().fit(np.column_stack([x, 2 * x]))
    assert model.explained_variance_ratio_[0] == pytest.approx(1.0)
    np.testing.assert_allclose(model.components_[0], np.array([1, 2]) / np.sqrt(5))


def test_matches_scikit_learn_up_to_sign():
    ours = PCA(n_components=3).fit(DATA)
    theirs = SklearnPCA(n_components=3).fit(DATA)
    np.testing.assert_allclose(ours.explained_variance_, theirs.explained_variance_)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, theirs.explained_variance_ratio_
    )
    # A component and its negative describe the same direction.
    np.testing.assert_allclose(
        np.abs(ours.components_), np.abs(theirs.components_), atol=1e-10
    )


def test_components_are_orthonormal():
    components = PCA().fit(DATA).components_
    np.testing.assert_allclose(components @ components.T, np.eye(5), atol=1e-10)


def test_all_components_reconstruct_exactly():
    model = PCA().fit(DATA)
    np.testing.assert_allclose(model.inverse_transform(model.transform(DATA)), DATA)
    assert model.explained_variance_ratio_.sum() == pytest.approx(1.0)


def test_scores_variance_matches_explained_variance():
    model = PCA(n_components=2)
    scores = model.fit_transform(DATA)
    np.testing.assert_allclose(scores.var(axis=0, ddof=1), model.explained_variance_)


def test_largest_loading_is_positive():
    components = PCA().fit(DATA).components_
    largest = components[np.arange(5), np.argmax(np.abs(components), axis=1)]
    assert (largest > 0).all()


def test_transform_before_fit_raises():
    with pytest.raises(NotFittedError):
        PCA().transform(DATA)


def test_too_many_components_is_rejected():
    with pytest.raises(ValueError, match="cannot exceed"):
        PCA(n_components=6).fit(DATA)
    with pytest.raises(ValueError, match="n_components"):
        PCA(n_components=0)
