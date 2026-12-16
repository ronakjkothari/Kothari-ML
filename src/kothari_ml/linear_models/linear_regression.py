"""Ordinary least-squares linear regression."""

from __future__ import annotations

from typing import Literal, Self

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


class LinearRegression:
    """Fit a straight line (or flat surface) that predicts a number.

    The model predicts ``y_hat = X w + b`` and chooses the weights ``w`` and
    intercept ``b`` that minimize the mean squared error

    ``L(w, b) = (1/n) * sum_i (y_i - x_i . w - b)^2``.

    Parameters
    ----------
    solver : {"normal_equation", "gradient_descent"}, default="normal_equation"
        How to find the minimum.

        - ``"normal_equation"`` solves for the point where the loss's slope is
          zero in one step, using least squares on ``[X, 1]``.
        - ``"gradient_descent"`` starts at zero and repeatedly steps downhill
          along the gradient ``dL/dw = (2/n) X^T (X w + b - y)``. Scale the
          features first, or the steps will be badly sized.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    max_iterations : int, default=10_000
        Most gradient-descent steps to take.
    tolerance : float, default=1e-8
        Gradient descent stops once the gradient's length falls below this.

    Attributes
    ----------
    coef_ : numpy.ndarray of shape (n_features,)
        Change in the prediction for a one-unit increase in each feature,
        holding the others fixed.
    intercept_ : float
        Prediction when every feature is 0.
    loss_history_ : numpy.ndarray or None
        Training loss at each gradient-descent step (``None`` for the normal
        equation).
    n_iterations_ : int
        Gradient-descent steps taken (0 for the normal equation).
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    The model assumes the target changes linearly with each feature. It is
    sensitive to outliers, because squaring makes one large miss count as much
    as many small ones.
    """

    def __init__(
        self,
        *,
        solver: Literal["normal_equation", "gradient_descent"] = "normal_equation",
        learning_rate: float = 0.01,
        max_iterations: int = 10_000,
        tolerance: float = 1e-8,
    ) -> None:
        if solver not in ("normal_equation", "gradient_descent"):
            raise ValueError(
                "solver must be 'normal_equation' or 'gradient_descent', "
                f"got {solver!r}"
            )
        self.solver = solver
        self.learning_rate = check_positive_float(learning_rate, "learning_rate")
        self.max_iterations = check_positive_int(max_iterations, "max_iterations")
        self.tolerance = check_positive_float(tolerance, "tolerance", allow_zero=True)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Learn the weights and intercept from training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs.
        targets : array-like of shape (n_samples,)
            Values to predict.

        Returns
        -------
        LinearRegression
            The fitted model.
        """
        inputs = check_features(features)
        outputs = check_targets(targets, inputs.shape[0])
        self.n_features_in_ = inputs.shape[1]

        if self.solver == "normal_equation":
            # Add a column of ones so the intercept is solved as one more weight.
            design = np.column_stack([inputs, np.ones(inputs.shape[0])])
            solution, *_ = np.linalg.lstsq(design, outputs, rcond=None)
            self.coef_ = solution[:-1]
            self.intercept_ = float(solution[-1])
            self.loss_history_ = None
            self.n_iterations_ = 0
            return self

        n_samples = inputs.shape[0]
        weights = np.zeros(inputs.shape[1])
        intercept = 0.0
        losses = []
        for _ in range(self.max_iterations):
            residuals = inputs @ weights + intercept - outputs
            losses.append(float(np.mean(residuals**2)))
            weight_gradient = (2.0 / n_samples) * inputs.T @ residuals
            intercept_gradient = 2.0 * residuals.mean()
            gradient_size = np.sqrt(
                weight_gradient @ weight_gradient + intercept_gradient**2
            )
            if gradient_size <= self.tolerance:
                break
            weights -= self.learning_rate * weight_gradient
            intercept -= self.learning_rate * intercept_gradient

        self.coef_ = weights
        self.intercept_ = float(intercept)
        self.loss_history_ = np.asarray(losses)
        self.n_iterations_ = len(losses)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict a value for each row: ``X w + b``."""
        check_is_fitted(self, "coef_")
        inputs = check_features(features)
        check_n_features(inputs, self.n_features_in_)
        return inputs @ self.coef_ + self.intercept_

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return R^2 on the given data (1 is perfect, 0 matches the average)."""
        return r2_score(np.asarray(targets, dtype=float), self.predict(features))
