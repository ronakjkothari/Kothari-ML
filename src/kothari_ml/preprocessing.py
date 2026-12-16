"""Feature scaling that learns from training data only."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import check_features, check_is_fitted, check_n_features


class StandardScaler:
    """Rescale each feature to mean 0 and standard deviation 1.

    For each column ``j``, ``z = (x - mean_j) / std_j``. Models that use
    distances or gradient descent need this, because a feature measured in
    hundreds of thousands (a credit limit) would otherwise drown out a feature
    measured in single digits (a repayment code).

    Fit the scaler on the training split only, then use the same fitted scaler
    on the validation and test splits. Fitting on all of the data would leak
    information about the test set into training.

    Attributes
    ----------
    mean_ : numpy.ndarray of shape (n_features,)
        Training mean of each feature.
    scale_ : numpy.ndarray of shape (n_features,)
        Training standard deviation of each feature. A constant feature gets a
        scale of 1 so that it is not divided by zero.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Learn each feature's mean and standard deviation.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training data.
        targets : ignored
            Accepted so the scaler can be used like the other models.

        Returns
        -------
        StandardScaler
            The fitted scaler.
        """
        array = check_features(features)
        self.mean_ = array.mean(axis=0)
        std = array.std(axis=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        self.n_features_in_ = array.shape[1]
        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Scale new data with the training mean and standard deviation."""
        check_is_fitted(self, "mean_")
        array = check_features(features)
        check_n_features(array, self.n_features_in_)
        return (array - self.mean_) / self.scale_

    def fit_transform(
        self, features: ArrayLike, targets: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Fit to the training data, then return it scaled."""
        return self.fit(features).transform(features)

    def inverse_transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Undo the scaling and return values in the original units."""
        check_is_fitted(self, "mean_")
        array = check_features(features)
        check_n_features(array, self.n_features_in_)
        return array * self.scale_ + self.mean_
