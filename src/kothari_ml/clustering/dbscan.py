"""DBSCAN: density-based clustering that also flags outliers."""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import (
    check_features,
    check_positive_float,
    check_positive_int,
    pairwise_squared_distances,
)

NOISE = -1
_CHUNK_SIZE = 1_000


class DBSCAN:
    """Group points that sit in dense regions and label isolated points as noise.

    K-means needs the number of clusters up front and assumes round clusters.
    DBSCAN instead defines a cluster as a dense, connected region:

    - A point's **neighborhood** is every point within distance ``eps`` of
      it, including itself.
    - A **core point** has at least ``min_samples`` points in its neighborhood.
    - A cluster grows outward from a core point. Every neighbor of a core point
      joins the cluster, and neighbors that are core points themselves keep the
      expansion going.
    - A **border point** is within ``eps`` of a core point without being one,
      so it joins a cluster but does not extend it.
    - Every remaining point is **noise**, labeled ``-1``.

    Because noise points sit far from any dense region, DBSCAN doubles as an
    outlier detector.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius. Too small and most points become noise; too large
        and separate groups merge into one.
    min_samples : int, default=5
        Points (including itself) a neighborhood needs for a core point.

    Attributes
    ----------
    labels_ : numpy.ndarray of shape (n_samples,)
        Cluster of each row, numbered from 0, or ``-1`` for noise.
    core_sample_indices_ : numpy.ndarray
        Row numbers of the core points.
    n_clusters_ : int
        Number of clusters found, not counting noise.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    One ``eps`` must suit every cluster, so clusters of very different density
    are hard to find together. Scale the features first. The neighbor search
    compares every pair of points, so the cost grows with the square of the
    number of rows; use a sample for large data. DBSCAN has no ``predict``,
    because a new point could change which points are core points.
    """

    def __init__(self, eps: float = 0.5, *, min_samples: int = 5) -> None:
        self.eps = check_positive_float(eps, "eps")
        self.min_samples = check_positive_int(min_samples, "min_samples")

    def _neighborhoods(self, data: NDArray[np.float64]) -> list[NDArray[np.intp]]:
        """Return the row numbers within ``eps`` of each row."""
        radius = self.eps**2
        neighborhoods: list[NDArray[np.intp]] = []
        for start in range(0, data.shape[0], _CHUNK_SIZE):
            squared = pairwise_squared_distances(
                data[start : start + _CHUNK_SIZE], data
            )
            neighborhoods.extend(np.flatnonzero(row <= radius) for row in squared)
        return neighborhoods

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Find the clusters and the noise points.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Data to cluster, ideally scaled.
        targets : ignored
            DBSCAN does not use labels.

        Returns
        -------
        DBSCAN
            The fitted model.
        """
        data = check_features(features)
        neighborhoods = self._neighborhoods(data)
        is_core = np.array([len(hood) >= self.min_samples for hood in neighborhoods])

        labels = np.full(data.shape[0], NOISE)
        cluster = 0
        for start in np.flatnonzero(is_core):
            if labels[start] != NOISE:
                continue
            # Breadth-first search outward from an unvisited core point.
            labels[start] = cluster
            queue = deque([start])
            while queue:
                point = queue.popleft()
                if not is_core[point]:
                    continue  # border points join but do not spread the cluster
                for neighbor in neighborhoods[point]:
                    if labels[neighbor] == NOISE:
                        labels[neighbor] = cluster
                        queue.append(neighbor)
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.n_clusters_ = cluster
        self.n_features_in_ = data.shape[1]
        return self

    def fit_predict(
        self, features: ArrayLike, targets: ArrayLike | None = None
    ) -> NDArray[np.int64]:
        """Fit the model and return each row's cluster (``-1`` for noise)."""
        return self.fit(features).labels_
