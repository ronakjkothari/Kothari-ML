"""Scores for judging regression, classification and clustering results."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import check_features, pairwise_squared_distances


def _pair(targets: ArrayLike, predictions: ArrayLike) -> tuple[NDArray, NDArray]:
    """Convert two 1D inputs to arrays and check that their lengths match."""
    actual = np.asarray(targets)
    predicted = np.asarray(predictions)
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("targets and predictions must both be 1D")
    if actual.shape[0] != predicted.shape[0]:
        raise ValueError(
            f"targets have {actual.shape[0]} values but predictions have "
            f"{predicted.shape[0]}"
        )
    if actual.shape[0] == 0:
        raise ValueError("targets and predictions must not be empty")
    return actual, predicted


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def mean_squared_error(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Average squared miss: ``mean((y - y_hat)^2)``. Penalizes big misses most."""
    actual, predicted = _pair(targets, predictions)
    return float(np.mean((actual - predicted) ** 2))


def root_mean_squared_error(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Square root of the mean squared error, back in the target's units."""
    return float(np.sqrt(mean_squared_error(targets, predictions)))


def mean_absolute_error(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Average size of a miss: ``mean(|y - y_hat|)``, in the target's units."""
    actual, predicted = _pair(targets, predictions)
    return float(np.mean(np.abs(actual - predicted)))


def r2_score(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Share of the target's variation that the model explains.

    ``R^2 = 1 - SSE_model / SSE_mean``, where ``SSE_mean`` is the squared error
    from always predicting the average. 1 is perfect, 0 is no better than the
    average, and a negative value is worse than the average.
    """
    actual, predicted = _pair(targets, predictions)
    model_error = np.sum((actual - predicted) ** 2)
    baseline_error = np.sum((actual - actual.mean()) ** 2)
    if baseline_error == 0.0:
        raise ValueError("R^2 is undefined when every target value is the same")
    return float(1.0 - model_error / baseline_error)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def accuracy_score(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Share of predictions that match the true label."""
    actual, predicted = _pair(targets, predictions)
    return float(np.mean(actual == predicted))


def confusion_matrix(targets: ArrayLike, predictions: ArrayLike) -> NDArray[np.int64]:
    """Count true and false predictions for binary 0/1 labels.

    Returns
    -------
    numpy.ndarray of shape (2, 2)
        ``[[true negatives, false positives], [false negatives, true positives]]``.
        Rows are the true label and columns are the predicted label.
    """
    actual, predicted = _pair(targets, predictions)
    matrix = np.zeros((2, 2), dtype=np.int64)
    for true_label in (0, 1):
        for predicted_label in (0, 1):
            matrix[true_label, predicted_label] = np.sum(
                (actual == true_label) & (predicted == predicted_label)
            )
    return matrix


def precision_score(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Of the cases predicted positive, the share that really are positive.

    Returns 0 when nothing is predicted positive.
    """
    (_, false_positive), (_, true_positive) = confusion_matrix(targets, predictions)
    predicted_positive = true_positive + false_positive
    return float(true_positive / predicted_positive) if predicted_positive else 0.0


def recall_score(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Of the cases that really are positive, the share the model caught.

    Returns 0 when there are no positive cases.
    """
    _, (false_negative, true_positive) = confusion_matrix(targets, predictions)
    actual_positive = true_positive + false_negative
    return float(true_positive / actual_positive) if actual_positive else 0.0


def f1_score(targets: ArrayLike, predictions: ArrayLike) -> float:
    """Harmonic mean of precision and recall. High only if both are high."""
    precision = precision_score(targets, predictions)
    recall = recall_score(targets, predictions)
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def roc_auc_score(targets: ArrayLike, scores: ArrayLike) -> float:
    """Chance that a random positive case scores higher than a random negative.

    0.5 means the scores rank cases no better than a coin flip and 1.0 means
    every positive outranks every negative. Computed from ranks, with ties
    counted as half.

    Parameters
    ----------
    targets : array-like of shape (n_samples,)
        True 0/1 labels.
    scores : array-like of shape (n_samples,)
        Predicted probability or score for class 1.
    """
    actual, score = _pair(targets, scores)
    positive = actual == 1
    n_positive = int(positive.sum())
    n_negative = actual.shape[0] - n_positive
    if n_positive == 0 or n_negative == 0:
        raise ValueError("ROC AUC needs at least one positive and one negative case")

    # Rank every score from 1 (lowest) upward, giving tied scores their average rank.
    order = np.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    ranks = np.empty(score.shape[0], dtype=float)
    start = 0
    while start < sorted_scores.shape[0]:
        end = start
        while (
            end + 1 < sorted_scores.shape[0]
            and sorted_scores[end + 1] == sorted_scores[start]
        ):
            end += 1
        ranks[order[start : end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1

    positive_rank_sum = ranks[positive].sum()
    wins = positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    return float(wins / (n_positive * n_negative))


def roc_curve(
    targets: ArrayLike, scores: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Trace the trade-off between catching positives and raising false alarms.

    Each distinct score, from highest to lowest, is tried as a cutoff. At each
    cutoff, the true positive rate (share of real positives flagged) and the
    false positive rate (share of real negatives flagged) are recorded. The
    area under this curve is ``roc_auc_score``.

    Returns
    -------
    false_positive_rate, true_positive_rate, thresholds : numpy.ndarray
        One entry per cutoff, starting with ``(0, 0)`` at a cutoff of infinity.
    """
    actual, score = _pair(targets, scores)
    positive = actual == 1
    n_positive = positive.sum()
    n_negative = actual.shape[0] - n_positive
    if n_positive == 0 or n_negative == 0:
        raise ValueError(
            "an ROC curve needs at least one positive and one negative case"
        )
    order = np.argsort(-score, kind="mergesort")
    sorted_scores, sorted_positive = score[order], positive[order]
    # Keep the last row of each run of tied scores, where every tie is flagged.
    last_of_tie = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    true_positives = np.cumsum(sorted_positive)[last_of_tie]
    false_positives = np.cumsum(~sorted_positive)[last_of_tie]
    thresholds = np.r_[np.inf, sorted_scores[last_of_tie]]
    return (
        np.r_[0.0, false_positives / n_negative],
        np.r_[0.0, true_positives / n_positive],
        thresholds,
    )


def log_loss(targets: ArrayLike, probabilities: ArrayLike) -> float:
    """Average negative log-likelihood of 0/1 labels under predicted probabilities.

    Probabilities are clipped away from 0 and 1 so the loss stays finite.
    """
    actual, probability = _pair(targets, probabilities)
    clipped = np.clip(probability.astype(float), 1e-15, 1.0 - 1e-15)
    return float(
        -np.mean(actual * np.log(clipped) + (1 - actual) * np.log(1 - clipped))
    )


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def silhouette_score(features: ArrayLike, labels: ArrayLike) -> float:
    """Average of how well each point fits its own cluster versus the next best.

    For each point, ``a`` is the mean distance to its own cluster and ``b`` is
    the mean distance to the nearest other cluster. The point's silhouette is
    ``(b - a) / max(a, b)``: close to 1 when clusters are tight and well
    separated, near 0 when they overlap. Points labeled ``-1`` (DBSCAN noise)
    are left out. The cost grows with the square of the number of points, so
    pass a sample for large data.
    """
    data = check_features(features)
    cluster_labels = np.asarray(labels)
    if cluster_labels.shape != (data.shape[0],):
        raise ValueError("labels must have one value per row of features")
    keep = cluster_labels != -1
    data, cluster_labels = data[keep], cluster_labels[keep]
    clusters = np.unique(cluster_labels)
    if clusters.size < 2:
        raise ValueError("silhouette needs at least 2 clusters")

    distances = np.sqrt(pairwise_squared_distances(data, data))
    # mean_distance[i, c] = average distance from point i to points in cluster c
    mean_distance = np.empty((data.shape[0], clusters.size))
    for column, cluster in enumerate(clusters):
        members = cluster_labels == cluster
        totals = distances[:, members].sum(axis=1)
        # A point's own cluster excludes the point itself.
        counts = np.where(members, members.sum() - 1, members.sum())
        mean_distance[:, column] = np.divide(
            totals, counts, out=np.zeros_like(totals), where=counts > 0
        )

    own = np.searchsorted(clusters, cluster_labels)
    rows = np.arange(data.shape[0])
    within = mean_distance[rows, own]
    mean_distance[rows, own] = np.inf
    nearest_other = mean_distance.min(axis=1)
    silhouettes = (nearest_other - within) / np.maximum(within, nearest_other)
    # A point alone in its cluster has a silhouette of 0 by convention.
    cluster_sizes = np.array([np.sum(cluster_labels == c) for c in clusters])[own]
    silhouettes[cluster_sizes == 1] = 0.0
    return float(np.mean(silhouettes))
