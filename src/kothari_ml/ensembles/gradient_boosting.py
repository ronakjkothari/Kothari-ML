"""Gradient boosting for regression with squared error."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import (
    check_features,
    check_is_fitted,
    check_n_features,
    check_positive_float,
    check_positive_int,
    check_targets,
)
from kothari_ml.metrics import r2_score
from kothari_ml.trees import DecisionTreeRegressor


class GradientBoostingRegressor:
    """Build a sequence of small trees, each correcting the last one's mistakes.

    A random forest grows its trees independently and averages them. Boosting
    grows them one after another:

    1. Start by predicting the training average for every row: ``F_0 = mean(y)``.
    2. Compute each row's residual ``r = y - F_{m-1}``, what is still unexplained.
    3. Fit a small regression tree ``h_m`` to those residuals.
    4. Move a small step toward it: ``F_m = F_{m-1} + learning_rate * h_m``.

    For squared error, the residual is exactly the negative gradient of the
    loss with respect to the prediction, so each tree is a step of gradient
    descent taken in "function space".

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees (boosting steps).
    learning_rate : float, default=0.1
        How much of each tree's correction to apply. Smaller steps usually
        generalize better but need more trees.
    max_depth : int, default=3
        Depth of each tree. Shallow trees keep each correction simple.
    min_samples_leaf : int, default=1
        Fewest rows allowed in a leaf.
    subsample : float, default=1.0
        Share of rows, drawn without replacement, used to fit each tree. Values
        below 1 add randomness that often reduces overfitting.
    random_state : int, optional
        Seed for row subsampling and tree tie-breaking.

    Attributes
    ----------
    init_ : float
        The starting prediction, the training mean.
    estimators_ : list of DecisionTreeRegressor
        The fitted trees, in order.
    train_loss_ : numpy.ndarray of shape (n_estimators,)
        Training mean squared error after each tree.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Average of the trees' feature importances.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = check_positive_int(n_estimators, "n_estimators")
        self.learning_rate = check_positive_float(learning_rate, "learning_rate")
        self.max_depth = check_positive_int(max_depth, "max_depth")
        self.min_samples_leaf = check_positive_int(min_samples_leaf, "min_samples_leaf")
        if not 0.0 < subsample <= 1.0:
            raise ValueError(f"subsample must be in (0, 1], got {subsample}")
        self.subsample = float(subsample)
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the trees one at a time to the current residuals.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs.
        targets : array-like of shape (n_samples,)
            Values to predict.

        Returns
        -------
        GradientBoostingRegressor
            The fitted model.
        """
        inputs = check_features(features)
        outputs = check_targets(targets, inputs.shape[0])
        rng = np.random.default_rng(self.random_state)
        n_samples = inputs.shape[0]
        n_rows_per_tree = max(1, int(round(self.subsample * n_samples)))

        self.init_ = float(outputs.mean())
        current = np.full(n_samples, self.init_)
        self.estimators_ = []
        losses = []
        for _ in range(self.n_estimators):
            residuals = outputs - current
            if n_rows_per_tree < n_samples:
                rows = rng.choice(n_samples, size=n_rows_per_tree, replace=False)
            else:
                rows = np.arange(n_samples)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(2**31)),
            ).fit(inputs[rows], residuals[rows])
            current = current + self.learning_rate * tree.predict(inputs)
            self.estimators_.append(tree)
            losses.append(float(np.mean((outputs - current) ** 2)))

        self.train_loss_ = np.asarray(losses)
        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in self.estimators_], axis=0
        )
        self.n_features_in_ = inputs.shape[1]
        return self

    def staged_predict(self, features: ArrayLike) -> Iterator[NDArray[np.float64]]:
        """Yield the predictions after each tree is added.

        Useful for plotting validation error against the number of trees.
        """
        check_is_fitted(self, "estimators_")
        inputs = check_features(features)
        check_n_features(inputs, self.n_features_in_)
        prediction = np.full(inputs.shape[0], self.init_)
        for tree in self.estimators_:
            prediction = prediction + self.learning_rate * tree.predict(inputs)
            yield prediction

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the starting average plus every tree's scaled correction."""
        *_, final = self.staged_predict(features)
        return final

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return R^2 on the given data."""
        return r2_score(np.asarray(targets, dtype=float), self.predict(features))
