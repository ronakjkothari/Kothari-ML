"""Tests for LogisticRegression."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from kothari_ml._validation import NotFittedError
from kothari_ml.linear_models import LogisticRegression, sigmoid

RNG = np.random.default_rng(0)
FEATURES = RNG.normal(size=(300, 3))
TARGETS = (FEATURES @ np.array([2.0, -1.0, 0.5]) + RNG.normal(0, 1, 300) > 0).astype(
    int
)


def test_sigmoid_known_values_and_no_overflow():
    np.testing.assert_allclose(sigmoid(np.array([0.0])), [0.5])
    assert sigmoid(np.array([np.log(3)]))[0] == pytest.approx(0.75)
    extremes = sigmoid(np.array([-1000.0, 1000.0]))
    np.testing.assert_allclose(extremes, [0.0, 1.0])


def test_matches_unpenalized_scikit_learn():
    model = LogisticRegression(learning_rate=0.5, max_iterations=20_000, tolerance=1e-9)
    model.fit(FEATURES, TARGETS)
    reference = SklearnLogisticRegression(C=np.inf, tol=1e-10, max_iter=10_000)
    reference.fit(FEATURES, TARGETS)
    np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-3)
    np.testing.assert_allclose(
        model.predict_proba(FEATURES), reference.predict_proba(FEATURES), atol=1e-4
    )


def test_matches_scikit_learn_with_l2_penalty():
    # scikit-learn's C is 1 / (n_samples * l2_penalty) for this loss.
    l2 = 0.05
    model = LogisticRegression(
        learning_rate=0.5, max_iterations=20_000, tolerance=1e-9, l2_penalty=l2
    ).fit(FEATURES, TARGETS)
    reference = SklearnLogisticRegression(C=1 / (len(TARGETS) * l2), tol=1e-10)
    reference.fit(FEATURES, TARGETS)
    np.testing.assert_allclose(model.coef_, reference.coef_[0], atol=1e-3)


def test_balanced_weights_raise_recall_on_rare_class():
    rare = (FEATURES[:, 0] > 1.2).astype(int)  # about 12% positives
    plain = LogisticRegression().fit(FEATURES[:, 1:], rare)
    balanced = LogisticRegression(class_weight="balanced").fit(FEATURES[:, 1:], rare)
    assert (
        balanced.predict(FEATURES[:, 1:]).mean() > plain.predict(FEATURES[:, 1:]).mean()
    )


def test_probabilities_are_valid():
    probabilities = LogisticRegression().fit(FEATURES, TARGETS).predict_proba(FEATURES)
    assert probabilities.shape == (300, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_threshold_changes_predictions():
    low = LogisticRegression(threshold=0.2).fit(FEATURES, TARGETS)
    high = LogisticRegression(threshold=0.8).fit(FEATURES, TARGETS)
    assert low.predict(FEATURES).sum() > high.predict(FEATURES).sum()


def test_loss_decreases():
    model = LogisticRegression().fit(FEATURES, TARGETS)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        LogisticRegression().predict_proba(FEATURES)


@pytest.mark.parametrize(
    ("targets", "message"),
    [(np.full(300, 2), "0 or 1"), (np.zeros(300), "both classes")],
)
def test_invalid_labels_are_rejected(targets, message):
    with pytest.raises(ValueError, match=message):
        LogisticRegression().fit(FEATURES, targets)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"threshold": 1.0}, "threshold"),
        ({"class_weight": "heavy"}, "class_weight"),
        ({"l2_penalty": -1}, "l2_penalty"),
    ],
)
def test_invalid_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        LogisticRegression(**settings)
