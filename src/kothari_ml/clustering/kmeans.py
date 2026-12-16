"""K-means clustering."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import (
    check_features,
    check_is_fitted,
    check_n_features,
    check_positive_float,
    check_positive_int,
    pairwise_squared_distances,
)


class KMeans:
    """Split the data into ``k`` groups around ``k`` center points.

    K-means looks for centers ``c_1, ..., c_k`` that minimize the **inertia**,
    the total squared distance from each point to its nearest center:

    ``inertia = sum_i min_j |x_i - c_j|^2``.

    It alternates two steps until the centers stop moving (Lloyd's algorithm):

    1. **Assign** each point to its nearest center.
    2. **Update** each center to the mean of the points assigned to it.

    Neither step can raise the inertia, so the loop always settles, but it can
    settle in a poor local minimum. To guard against that, the starting
    centers are chosen with k-means++ (spread out, each new center picked with
    probability proportional to its squared distance from the existing ones),
    and the whole procedure is run ``n_init`` times, keeping the best run.

    Parameters
    ----------
    n_clusters : int, default=4
        Number of clusters ``k``.
    n_init : int, default=10
        Number of runs from different starting centers.
    max_iterations : int, default=300
        Most assign-and-update rounds per run.
    tolerance : float, default=1e-6
        A run stops once no center moves more than this.
    random_state : int, optional
        Seed for the starting centers.

    Attributes
    ----------
    cluster_centers_ : numpy.ndarray of shape (n_clusters, n_features)
        Final centers.
    labels_ : numpy.ndarray of shape (n_samples,)
        Cluster of each training row.
    inertia_ : float
        Total squared distance from each training row to its center.
    n_iterations_ : int
        Rounds used by the best run.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    K-means favors round clusters of similar size and is pulled by outliers.
    It always returns ``k`` clusters, even if the data has no real groups, so
    check the result with the silhouette score and by describing each cluster.
    """

    def __init__(
        self,
        n_clusters: int = 4,
        *,
        n_init: int = 10,
        max_iterations: int = 300,
        tolerance: float = 1e-6,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = check_positive_int(n_clusters, "n_clusters")
        self.n_init = check_positive_int(n_init, "n_init")
        self.max_iterations = check_positive_int(max_iterations, "max_iterations")
        self.tolerance = check_positive_float(tolerance, "tolerance", allow_zero=True)
        self.random_state = random_state

    def _plus_plus_centers(
        self, data: NDArray[np.float64], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """Choose spread-out starting centers with k-means++."""
        centers = [data[rng.integers(data.shape[0])]]
        closest = pairwise_squared_distances(data, centers[0][None, :])[:, 0]
        for _ in range(1, self.n_clusters):
            if closest.sum() == 0.0:  # every point already sits on a center
                choice = rng.integers(data.shape[0])
            else:
                choice = rng.choice(data.shape[0], p=closest / closest.sum())
            centers.append(data[choice])
            new_distances = pairwise_squared_distances(data, data[choice][None, :])[
                :, 0
            ]
            closest = np.minimum(closest, new_distances)
        return np.array(centers)

    def _run_once(
        self, data: NDArray[np.float64], rng: np.random.Generator
    ) -> tuple[NDArray[np.float64], NDArray[np.intp], float, int]:
        """One full k-means run from fresh k-means++ centers."""
        centers = self._plus_plus_centers(data, rng)
        rounds = 0
        for _ in range(self.max_iterations):
            rounds += 1
            labels = np.argmin(pairwise_squared_distances(data, centers), axis=1)
            new_centers = centers.copy()
            for cluster in range(self.n_clusters):
                members = data[labels == cluster]
                if members.shape[0] > 0:
                    new_centers[cluster] = members.mean(axis=0)
                else:
                    # An empty cluster restarts at the point farthest from its center.
                    distances = np.min(
                        pairwise_squared_distances(data, centers), axis=1
                    )
                    new_centers[cluster] = data[np.argmax(distances)]
            shift = np.max(np.sqrt(np.sum((new_centers - centers) ** 2, axis=1)))
            centers = new_centers
            if shift <= self.tolerance:
                break
        squared = pairwise_squared_distances(data, centers)
        labels = np.argmin(squared, axis=1)
        inertia = float(squared[np.arange(data.shape[0]), labels].sum())
        return centers, labels, inertia, rounds

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Find the cluster centers.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Data to cluster, ideally scaled.
        targets : ignored
            K-means does not use labels.

        Returns
        -------
        KMeans
            The fitted model.
        """
        data = check_features(features)
        if self.n_clusters > data.shape[0]:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot exceed the number of rows "
                f"({data.shape[0]})"
            )
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            run = self._run_once(data, rng)
            if best is None or run[2] < best[2]:
                best = run
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iterations_ = best
        self.n_features_in_ = data.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.intp]:
        """Assign each row to its nearest fitted center."""
        check_is_fitted(self, "cluster_centers_")
        data = check_features(features)
        check_n_features(data, self.n_features_in_)
        return np.argmin(
            pairwise_squared_distances(data, self.cluster_centers_), axis=1
        )

    def fit_predict(
        self, features: ArrayLike, targets: ArrayLike | None = None
    ) -> NDArray[np.intp]:
        """Fit the model and return each training row's cluster."""
        return self.fit(features).labels_
