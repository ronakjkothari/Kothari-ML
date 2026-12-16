"""Tests for the metrics, by hand and against scikit-learn."""

import numpy as np
import pytest
from sklearn import metrics as sk

from kothari_ml import metrics

RNG = np.random.default_rng(0)
LABELS = RNG.integers(0, 2, 200)
SCORES = np.clip(LABELS * 0.3 + RNG.normal(0.4, 0.25, 200), 0.01, 0.99)
PREDICTED = (SCORES >= 0.5).astype(int)


def test_regression_metrics_by_hand():
    actual, predicted = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 6.0])
    assert metrics.mean_squared_error(actual, predicted) == pytest.approx(3.0)
    assert metrics.root_mean_squared_error(actual, predicted) == pytest.approx(
        np.sqrt(3)
    )
    assert metrics.mean_absolute_error(actual, predicted) == pytest.approx(1.0)
    # SSE = 9, SSE around the mean = 2, so R^2 = 1 - 9/2
    assert metrics.r2_score(actual, predicted) == pytest.approx(-3.5)


def test_regression_metrics_match_scikit_learn():
    actual, predicted = RNG.normal(size=50), RNG.normal(size=50)
    assert metrics.r2_score(actual, predicted) == pytest.approx(
        sk.r2_score(actual, predicted)
    )
    assert metrics.mean_absolute_error(actual, predicted) == pytest.approx(
        sk.mean_absolute_error(actual, predicted)
    )


def test_confusion_matrix_by_hand():
    actual = np.array([0, 0, 1, 1, 1])
    predicted = np.array([0, 1, 0, 1, 1])
    np.testing.assert_array_equal(
        metrics.confusion_matrix(actual, predicted), [[1, 1], [1, 2]]
    )
    assert metrics.precision_score(actual, predicted) == pytest.approx(2 / 3)
    assert metrics.recall_score(actual, predicted) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (metrics.accuracy_score, sk.accuracy_score),
        (metrics.precision_score, sk.precision_score),
        (metrics.recall_score, sk.recall_score),
        (metrics.f1_score, sk.f1_score),
    ],
)
def test_classification_metrics_match_scikit_learn(ours, theirs):
    assert ours(LABELS, PREDICTED) == pytest.approx(theirs(LABELS, PREDICTED))


def test_roc_auc_by_hand_and_with_ties():
    # Perfect ranking, reversed ranking, and all scores tied.
    assert metrics.roc_auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.roc_auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert metrics.roc_auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_roc_auc_and_log_loss_match_scikit_learn():
    rounded = np.round(SCORES, 1)  # creates many ties
    assert metrics.roc_auc_score(LABELS, rounded) == pytest.approx(
        sk.roc_auc_score(LABELS, rounded)
    )
    assert metrics.log_loss(LABELS, SCORES) == pytest.approx(
        sk.log_loss(LABELS, SCORES)
    )


def test_silhouette_matches_scikit_learn():
    points = np.vstack([RNG.normal(0, 1, (30, 2)), RNG.normal(5, 1, (30, 2))])
    labels = np.array([0] * 30 + [1] * 30)
    assert metrics.silhouette_score(points, labels) == pytest.approx(
        sk.silhouette_score(points, labels)
    )


def test_silhouette_ignores_noise_points():
    points = np.vstack(
        [RNG.normal(0, 1, (20, 2)), RNG.normal(6, 1, (20, 2)), [[50, 50]]]
    )
    labels = np.array([0] * 20 + [1] * 20 + [-1])
    assert metrics.silhouette_score(points, labels) == pytest.approx(
        sk.silhouette_score(points[:-1], labels[:-1])
    )


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="predictions have"):
        metrics.accuracy_score([0, 1], [0])


def test_roc_auc_needs_both_classes():
    with pytest.raises(ValueError, match="positive and one negative"):
        metrics.roc_auc_score([1, 1], [0.2, 0.3])


def test_roc_curve_by_hand():
    fpr, tpr, thresholds = metrics.roc_curve([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    np.testing.assert_allclose(fpr, [0, 0, 0.5, 0.5, 1])
    np.testing.assert_allclose(tpr, [0, 0.5, 0.5, 1, 1])
    assert thresholds[0] == np.inf


def test_roc_curve_matches_scikit_learn_with_ties():
    rounded = np.round(SCORES, 1)
    ours = metrics.roc_curve(LABELS, rounded)
    theirs = sk.roc_curve(LABELS, rounded, drop_intermediate=False)
    np.testing.assert_allclose(ours[0], theirs[0])
    np.testing.assert_allclose(ours[1], theirs[1])
    area = np.trapezoid(ours[1], ours[0])
    assert area == pytest.approx(metrics.roc_auc_score(LABELS, rounded))
