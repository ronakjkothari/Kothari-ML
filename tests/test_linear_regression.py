"""Tests for LinearRegression."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from kothari_ml._validation import NotFittedError
from kothari_ml.linear_models import LinearRegression

SOLVERS = ["normal_equation", "gradient_descent"]


@pytest.mark.parametrize("solver", SOLVERS)
def test_recovers_an_exact_line(solver):
    # y = 2x + 3 with no noise, so the answer is known exactly.
    features = np.linspace(-1, 1, 21).reshape(-1, 1)
    targets = 2 * features[:, 0] + 3
    model = LinearRegression(solver=solver, learning_rate=0.1).fit(features, targets)
    assert model.coef_ == pytest.approx([2.0], abs=1e-6)
    assert model.intercept_ == pytest.approx(3.0, abs=1e-6)
    assert model.score(features, targets) == pytest.approx(1.0)


def test_both_solvers_match_scikit_learn():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(200, 4))
    targets = features @ np.array([1.5, -2.0, 0.0, 0.7]) + 4 + rng.normal(0, 0.5, 200)
    reference = SklearnLinearRegression().fit(features, targets)
    for solver in SOLVERS:
        model = LinearRegression(solver=solver, learning_rate=0.1).fit(
            features, targets
        )
        np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-5)
        assert model.intercept_ == pytest.approx(reference.intercept_, abs=1e-5)


def test_gradient_descent_loss_never_increases():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(100, 3))
    targets = features.sum(axis=1)
    model = LinearRegression(solver="gradient_descent", learning_rate=0.05).fit(
        features, targets
    )
    assert np.all(np.diff(model.loss_history_) <= 1e-12)
    assert model.n_iterations_ == len(model.loss_history_)


def test_prediction_shape():
    model = LinearRegression().fit(
        np.ones((5, 2)) * np.arange(5)[:, None], np.arange(5)
    )
    assert model.predict(np.zeros((3, 2))).shape == (3,)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError, match="Call fit"):
        LinearRegression().predict(np.ones((2, 1)))


@pytest.mark.parametrize(
    ("features", "targets", "message"),
    [
        (np.ones(3), np.ones(3), "2D"),
        (np.ones((3, 1)), np.ones(2), "must match"),
        (np.ones((3, 1)), np.array([1.0, np.nan, 2.0]), "NaN"),
    ],
)
def test_invalid_data_is_rejected(features, targets, message):
    with pytest.raises(ValueError, match=message):
        LinearRegression().fit(features, targets)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"solver": "magic"}, "solver"),
        ({"learning_rate": 0}, "learning_rate"),
        ({"max_iterations": 0}, "max_iterations"),
    ],
)
def test_invalid_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        LinearRegression(**settings)


def test_wrong_feature_count_at_predict():
    model = LinearRegression().fit(
        np.random.default_rng(0).normal(size=(10, 2)), np.ones(10)
    )
    with pytest.raises(ValueError, match="2 features"):
        model.predict(np.ones((1, 3)))
