"""K-nearest neighbors for classification and regression."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import (
    check_features,
    check_is_fitted,
    check_n_features,
    check_positive_int,
    check_targets,
    pairwise_squared_distances,
)
from kothari_ml.metrics import accuracy_score, r2_score

# Distances are computed this many rows at a time, so a large test set does not
# build one huge distance grid in memory.
_CHUNK_SIZE = 1_000


class _KNeighborsBase:
    """Shared storage and neighbor search for both KNN models."""

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
    ) -> None:
        self.n_neighbors = check_positive_int(n_neighbors, "n_neighbors")
        if weights not in ("uniform", "distance"):
            raise ValueError(
                f"weights must be 'uniform' or 'distance', got {weights!r}"
            )
        self.weights = weights

    def _store(self, features: ArrayLike, targets: ArrayLike) -> NDArray[np.float64]:
        """Validate and memorize the training data. KNN has no other training."""
        inputs = check_features(features)
        outputs = check_targets(targets, inputs.shape[0])
        if self.n_neighbors > inputs.shape[0]:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) cannot exceed the number of "
                f"training rows ({inputs.shape[0]})"
            )
        self.train_features_ = inputs
        self.n_features_in_ = inputs.shape[1]
        return outputs

    def kneighbors(
        self, features: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Find each row's nearest training rows.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Rows to look up.

        Returns
        -------
        distances : numpy.ndarray of shape (n_samples, n_neighbors)
            Euclidean distance to each neighbor, nearest first.
        indices : numpy.ndarray of shape (n_samples, n_neighbors)
            Row numbers of the neighbors in the training data.
        """
        check_is_fitted(self, "train_features_")
        queries = check_features(features)
        check_n_features(queries, self.n_features_in_)

        k = self.n_neighbors
        all_distances = np.empty((queries.shape[0], k))
        all_indices = np.empty((queries.shape[0], k), dtype=np.intp)
        for start in range(0, queries.shape[0], _CHUNK_SIZE):
            chunk = queries[start : start + _CHUNK_SIZE]
            squared = pairwise_squared_distances(chunk, self.train_features_)
            # argpartition finds the k smallest without fully sorting every row.
            nearest = np.argpartition(squared, k - 1, axis=1)[:, :k]
            nearest_squared = np.take_along_axis(squared, nearest, axis=1)
            order = np.argsort(nearest_squared, axis=1, kind="stable")
            all_indices[start : start + _CHUNK_SIZE] = np.take_along_axis(
                nearest, order, axis=1
            )
            all_distances[start : start + _CHUNK_SIZE] = np.sqrt(
                np.take_along_axis(nearest_squared, order, axis=1)
            )
        return all_distances, all_indices

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return how much each neighbor's vote counts.

        Uniform: every neighbor counts equally. Distance: closer neighbors count
        more (weight ``1 / d``); an exact match takes all of the weight.
        """
        if self.weights == "uniform":
            return np.ones_like(distances)
        exact = distances == 0.0
        with np.errstate(divide="ignore"):
            inverse = 1.0 / distances
        return np.where(exact.any(axis=1, keepdims=True), exact.astype(float), inverse)


class KNeighborsClassifier(_KNeighborsBase):
    """Classify a row by a vote among its ``k`` closest training rows.

    There is no training step beyond storing the data. To predict, the model
    measures the Euclidean distance ``sqrt(sum_j (x_j - x'_j)^2)`` from the new
    row to every training row, keeps the ``k`` closest, and returns the class
    with the most (optionally distance-weighted) votes.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors ``k``. Small ``k`` follows the training data
        closely and can be noisy; large ``k`` smooths over local detail.
    weights : {"uniform", "distance"}, default="uniform"
        Whether every neighbor votes equally or closer neighbors count more.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted class labels seen during ``fit``.
    train_features_ : numpy.ndarray of shape (n_samples, n_features)
        Stored training rows.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Distances treat every feature equally, so scale the features first. With
    many features, all points start to look equally far apart, and neighbors
    become less meaningful.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the training rows and their labels."""
        self._store(features, targets)
        # Keep the labels' original type (for example integers 0 and 1).
        self.classes_, self._encoded_labels = np.unique(
            np.asarray(targets), return_inverse=True
        )
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return each class's share of the (weighted) neighbor votes.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_classes)
            Columns follow ``classes_``.
        """
        distances, indices = self.kneighbors(features)
        votes = self._neighbor_weights(distances)
        neighbor_classes = self._encoded_labels[indices]
        totals = np.zeros((indices.shape[0], self.classes_.size))
        for column in range(self.classes_.size):
            totals[:, column] = np.sum(votes * (neighbor_classes == column), axis=1)
        return totals / totals.sum(axis=1, keepdims=True)

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the class with the most votes. Ties go to the smaller label."""
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return accuracy on the given data."""
        return accuracy_score(np.asarray(targets, dtype=float), self.predict(features))


class KNeighborsRegressor(_KNeighborsBase):
    """Predict a number as the average of the ``k`` closest training targets.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors ``k``.
    weights : {"uniform", "distance"}, default="uniform"
        Whether to take a plain average or weight closer neighbors more.

    Attributes
    ----------
    train_features_ : numpy.ndarray of shape (n_samples, n_features)
        Stored training rows.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store the training rows and their targets."""
        self._train_targets = self._store(features, targets)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the (weighted) average target of each row's neighbors."""
        distances, indices = self.kneighbors(features)
        votes = self._neighbor_weights(distances)
        return np.sum(votes * self._train_targets[indices], axis=1) / votes.sum(axis=1)

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return R^2 on the given data."""
        return r2_score(np.asarray(targets, dtype=float), self.predict(features))
