"""Principal component analysis."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import (
    check_features,
    check_is_fitted,
    check_n_features,
    check_positive_int,
)


class PCA:
    """Summarize many correlated features with a few uncorrelated directions.

    When features move together (a cardholder's six monthly bills, for
    example), much of the data lies along a few directions. PCA finds them:

    1. Center each feature by subtracting its training mean.
    2. Take the singular value decomposition ``X_c = U S V^T``. The rows of
       ``V^T`` are the **principal components**, orthogonal directions sorted
       by how much variance the data has along each one.
    3. Project onto the first ``k``: ``scores = X_c V_k``.

    The variance along component ``i`` is ``S_i^2 / (n - 1)``. Keeping the
    first few components keeps most of the variation in far fewer columns.

    Parameters
    ----------
    n_components : int, optional
        Number of components to keep. ``None`` keeps
        ``min(n_samples, n_features)``.

    Attributes
    ----------
    components_ : numpy.ndarray of shape (n_components, n_features)
        Principal directions, one per row. Each row's entries (loadings) show
        how much each original feature contributes.
    explained_variance_ : numpy.ndarray of shape (n_components,)
        Variance along each component.
    explained_variance_ratio_ : numpy.ndarray of shape (n_components,)
        Share of the total variance along each component.
    singular_values_ : numpy.ndarray of shape (n_components,)
        Singular values ``S_i``.
    mean_ : numpy.ndarray of shape (n_features,)
        Training mean of each feature.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    PCA looks for directions of large variance, so a feature in large units
    dominates unless the features are scaled first. A component's sign is
    arbitrary; this class makes each component's largest loading positive so
    results are repeatable.
    """

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = (
            None
            if n_components is None
            else check_positive_int(n_components, "n_components")
        )

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Find the principal components of the training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training data, ideally scaled.
        targets : ignored
            Accepted for a consistent interface. PCA does not use labels.

        Returns
        -------
        PCA
            The fitted model.
        """
        data = check_features(features)
        n_samples, n_features = data.shape
        if n_samples < 2:
            raise ValueError("PCA needs at least 2 rows")
        largest = min(n_samples, n_features)
        n_keep = largest if self.n_components is None else self.n_components
        if n_keep > largest:
            raise ValueError(
                f"n_components ({n_keep}) cannot exceed min(n_samples, n_features) "
                f"= {largest}"
            )

        self.mean_ = data.mean(axis=0)
        centered = data - self.mean_
        _, singular_values, directions = np.linalg.svd(centered, full_matrices=False)

        # Flip each direction so its largest loading is positive.
        largest_loading = np.argmax(np.abs(directions), axis=1)
        signs = np.sign(directions[np.arange(directions.shape[0]), largest_loading])
        directions = directions * signs[:, None]

        variances = singular_values**2 / (n_samples - 1)
        self.components_ = directions[:n_keep]
        self.singular_values_ = singular_values[:n_keep]
        self.explained_variance_ = variances[:n_keep]
        total_variance = np.sum(centered**2) / (n_samples - 1)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        self.n_features_in_ = n_features
        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project rows onto the components: ``(X - mean) V_k``."""
        check_is_fitted(self, "components_")
        data = check_features(features)
        check_n_features(data, self.n_features_in_)
        return (data - self.mean_) @ self.components_.T

    def fit_transform(
        self, features: ArrayLike, targets: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Fit to the data, then return its component scores."""
        return self.fit(features).transform(features)

    def inverse_transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Map component scores back to the original features.

        With fewer components than features, this is the closest
        reconstruction those components allow, and the gap shows what was lost.
        """
        check_is_fitted(self, "components_")
        values = check_features(scores, name="scores")
        check_n_features(values, self.components_.shape[0])
        return values @ self.components_ + self.mean_
