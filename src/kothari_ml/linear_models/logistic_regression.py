"""Binary logistic regression trained with gradient descent."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import (
    check_binary_targets,
    check_class_weight,
    check_features,
    check_is_fitted,
    check_n_features,
    check_positive_float,
    check_positive_int,
    sample_weights,
)
from kothari_ml.metrics import accuracy_score


def sigmoid(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Squash any real number into a probability between 0 and 1.

    ``sigmoid(z) = 1 / (1 + exp(-z))``, written with ``logaddexp`` so very
    large or very negative scores do not overflow.
    """
    return np.exp(-np.logaddexp(0.0, -scores))


class LogisticRegression:
    """Predict the probability that a 0/1 outcome is 1.

    The model scores each row with ``z = x . w + b`` and turns the score into a
    probability with ``p = sigmoid(z)``. It chooses ``w`` and ``b`` to minimize
    the average log loss (cross-entropy)

    ``L = -(1/n) * sum_i [y_i log p_i + (1 - y_i) log(1 - p_i)] + (l2/2) |w|^2``,

    which heavily penalizes confident wrong answers. The loss has no closed-form
    minimum, so the model uses gradient descent with
    ``dL/dw = (1/n) X^T (p - y) + l2 * w`` and ``dL/db = mean(p - y)``.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Gradient-descent step size. Scale the features first.
    max_iterations : int, default=2_000
        Most gradient-descent steps to take.
    tolerance : float, default=1e-6
        Training stops once the gradient's length falls below this.
    l2_penalty : float, default=0.0
        Strength of the penalty on large weights. Larger values shrink the
        weights toward 0, which can help with correlated features.
    class_weight : {None, "balanced"}, default=None
        ``"balanced"`` weights each class equally in the loss, so a rare class
        (like defaults) is not ignored.
    threshold : float, default=0.5
        Probability at or above which ``predict`` returns 1.

    Attributes
    ----------
    coef_ : numpy.ndarray of shape (n_features,)
        Change in the log-odds of class 1 for a one-unit increase in each feature.
    intercept_ : float
        Log-odds of class 1 when every feature is 0.
    classes_ : numpy.ndarray
        ``array([0, 1])``.
    loss_history_ : numpy.ndarray
        Training loss at each step.
    n_iterations_ : int
        Steps taken.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    The boundary between the classes is a straight line (a flat surface in
    more dimensions), so the model cannot learn curved patterns unless they are
    built into the features.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iterations: int = 2_000,
        tolerance: float = 1e-6,
        l2_penalty: float = 0.0,
        class_weight: str | None = None,
        threshold: float = 0.5,
    ) -> None:
        self.learning_rate = check_positive_float(learning_rate, "learning_rate")
        self.max_iterations = check_positive_int(max_iterations, "max_iterations")
        self.tolerance = check_positive_float(tolerance, "tolerance", allow_zero=True)
        self.l2_penalty = check_positive_float(
            l2_penalty, "l2_penalty", allow_zero=True
        )
        self.class_weight = check_class_weight(class_weight)
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
        self.threshold = float(threshold)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Learn the weights and intercept with gradient descent.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs.
        targets : array-like of shape (n_samples,)
            Labels, each 0 or 1.

        Returns
        -------
        LogisticRegression
            The fitted model.
        """
        inputs = check_features(features)
        labels = check_binary_targets(targets, inputs.shape[0])
        weights_per_row = sample_weights(labels, self.class_weight)
        weights_per_row = weights_per_row / weights_per_row.sum()

        weights = np.zeros(inputs.shape[1])
        intercept = 0.0
        losses = []
        for _ in range(self.max_iterations):
            scores = inputs @ weights + intercept
            # log(1 + e^z) - y z is the log loss written so it never overflows.
            row_losses = np.logaddexp(0.0, scores) - labels * scores
            penalty = 0.5 * self.l2_penalty * weights @ weights
            losses.append(float(weights_per_row @ row_losses + penalty))

            errors = weights_per_row * (sigmoid(scores) - labels)
            weight_gradient = inputs.T @ errors + self.l2_penalty * weights
            intercept_gradient = errors.sum()
            gradient_size = np.sqrt(
                weight_gradient @ weight_gradient + intercept_gradient**2
            )
            if gradient_size <= self.tolerance:
                break
            weights -= self.learning_rate * weight_gradient
            intercept -= self.learning_rate * intercept_gradient

        self.coef_ = weights
        self.intercept_ = float(intercept)
        self.classes_ = np.array([0, 1])
        self.loss_history_ = np.asarray(losses)
        self.n_iterations_ = len(losses)
        self.n_features_in_ = inputs.shape[1]
        return self

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the raw score ``z = x . w + b`` (the log-odds of class 1)."""
        check_is_fitted(self, "coef_")
        inputs = check_features(features)
        check_n_features(inputs, self.n_features_in_)
        return inputs @ self.coef_ + self.intercept_

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities.

        Returns
        -------
        numpy.ndarray of shape (n_samples, 2)
            Column 0 is the probability of class 0 and column 1 of class 1.
        """
        positive = sigmoid(self.decision_function(features))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return 1 where the probability of class 1 is at least ``threshold``."""
        return (self.predict_proba(features)[:, 1] >= self.threshold).astype(np.int64)

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return accuracy on the given data."""
        return accuracy_score(np.asarray(targets), self.predict(features))
