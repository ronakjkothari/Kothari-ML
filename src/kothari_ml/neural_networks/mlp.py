"""A feed-forward neural network (multilayer perceptron) for 0/1 outcomes."""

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
from kothari_ml.linear_models import sigmoid
from kothari_ml.metrics import accuracy_score

Layer = tuple[NDArray[np.float64], NDArray[np.float64]]


def relu(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rectified linear unit: keep positive values and turn negatives into 0."""
    return np.maximum(values, 0.0)


class MLPClassifier:
    """Binary classifier built from layers of weighted sums and bends.

    Logistic regression computes one weighted sum of the inputs and squashes it
    into a probability, so its boundary between classes is a straight line. A
    network first builds many new features from the inputs, then runs logistic
    regression on those:

    - **Hidden layer.** ``h = relu(x W_1 + b_1)``. Each hidden unit is a
      weighted sum of the inputs passed through ReLU, which zeroes out
      negatives. That bend is what lets the network learn curved boundaries.
    - **Output.** ``p = sigmoid(h W_2 + b_2)``, the probability of class 1.

    Training minimizes the same log loss as logistic regression, plus an
    optional L2 penalty on the weights. **Backpropagation** applies the chain
    rule from the output back to the input to get every weight's gradient,
    and **mini-batch gradient descent with momentum** updates the weights a
    small batch of rows at a time.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(16,)
        Number of units in each hidden layer. ``(32, 16)`` means two layers.
    learning_rate : float, default=0.01
        Step size for each update.
    momentum : float, default=0.9
        Share of the previous update carried into the next one. Momentum keeps
        the network moving in a consistent direction and smooths out noisy
        mini-batch gradients. Use 0 for plain gradient descent.
    n_epochs : int, default=100
        Passes through the full training data.
    batch_size : int, default=64
        Rows per update.
    l2_penalty : float, default=0.0
        Strength of the penalty on large weights.
    class_weight : {None, "balanced"}, default=None
        ``"balanced"`` weights each class equally in the loss.
    threshold : float, default=0.5
        Probability at or above which ``predict`` returns 1.
    random_state : int, optional
        Seed for the starting weights and batch order.

    Attributes
    ----------
    weights_ : list of numpy.ndarray
        Weight matrix of each layer, input to output.
    biases_ : list of numpy.ndarray
        Bias vector of each layer.
    loss_history_ : numpy.ndarray of shape (n_epochs,)
        Training loss after each epoch.
    classes_ : numpy.ndarray
        ``array([0, 1])``.
    n_features_in_ : int
        Number of features seen during ``fit``.

    Notes
    -----
    Scale the features first. The loss is not convex, so different seeds can
    end at different solutions; compare several seeds before trusting a result.
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (16,),
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        n_epochs: int = 100,
        batch_size: int = 64,
        l2_penalty: float = 0.0,
        class_weight: str | None = None,
        threshold: float = 0.5,
        random_state: int | None = None,
    ) -> None:
        if len(hidden_layer_sizes) == 0:
            raise ValueError("hidden_layer_sizes needs at least one layer")
        self.hidden_layer_sizes = tuple(
            check_positive_int(size, "each hidden layer size")
            for size in hidden_layer_sizes
        )
        self.learning_rate = check_positive_float(learning_rate, "learning_rate")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        self.momentum = float(momentum)
        self.n_epochs = check_positive_int(n_epochs, "n_epochs")
        self.batch_size = check_positive_int(batch_size, "batch_size")
        self.l2_penalty = check_positive_float(
            l2_penalty, "l2_penalty", allow_zero=True
        )
        self.class_weight = check_class_weight(class_weight)
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
        self.threshold = float(threshold)
        self.random_state = random_state

    # --- the math --------------------------------------------------------

    def _initial_layers(self, n_features: int, rng: np.random.Generator) -> list[Layer]:
        """Start each weight at a small random value scaled to the layer's width.

        He initialization (``std = sqrt(2 / inputs)``) keeps the signal from
        shrinking or exploding as it passes through ReLU layers. Random starting
        weights also make the hidden units differ from one another.
        """
        sizes = [n_features, *self.hidden_layer_sizes, 1]
        return [
            (
                rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)),
                np.zeros(fan_out),
            )
            for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True)
        ]

    @staticmethod
    def _forward(
        inputs: NDArray[np.float64], layers: list[Layer]
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        """Run the inputs through every layer.

        Returns the activations entering each layer (needed for the backward
        pass) and the output scores ``z`` before the sigmoid.
        """
        activations = [inputs]
        for weights, bias in layers[:-1]:
            activations.append(relu(activations[-1] @ weights + bias))
        output_weights, output_bias = layers[-1]
        scores = (activations[-1] @ output_weights + output_bias)[:, 0]
        return activations, scores

    def _loss_and_gradients(
        self,
        inputs: NDArray[np.float64],
        labels: NDArray[np.float64],
        row_weights: NDArray[np.float64],
        layers: list[Layer],
    ) -> tuple[float, list[Layer]]:
        """Return the loss and each layer's ``(dL/dW, dL/db)`` by backpropagation.

        ``row_weights`` must sum to 1; plain averaging uses ``1 / n`` per row.
        """
        activations, scores = self._forward(inputs, layers)
        row_losses = np.logaddexp(0.0, scores) - labels * scores
        penalty = 0.5 * self.l2_penalty * sum(np.sum(w**2) for w, _ in layers)
        loss = float(row_weights @ row_losses + penalty)

        # For sigmoid plus log loss, dL/dz simplifies to (p - y), per row.
        upstream = (row_weights * (sigmoid(scores) - labels))[:, None]
        gradients: list[Layer] = []
        for index in range(len(layers) - 1, -1, -1):
            weights, _ = layers[index]
            layer_input = activations[index]
            gradients.append(
                (
                    layer_input.T @ upstream + self.l2_penalty * weights,
                    upstream.sum(axis=0),
                )
            )
            if index > 0:
                # Chain rule back through the weights, then through ReLU,
                # whose slope is 1 where its input was positive and 0 elsewhere.
                upstream = (upstream @ weights.T) * (layer_input > 0)
        return loss, gradients[::-1]

    # --- public interface ------------------------------------------------

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train the network with mini-batch gradient descent and momentum.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs, ideally scaled.
        targets : array-like of shape (n_samples,)
            Labels, each 0 or 1.

        Returns
        -------
        MLPClassifier
            The fitted network.
        """
        inputs = check_features(features)
        labels = check_binary_targets(targets, inputs.shape[0])
        weights_per_row = sample_weights(labels, self.class_weight)
        rng = np.random.default_rng(self.random_state)
        n_samples = inputs.shape[0]

        layers = self._initial_layers(inputs.shape[1], rng)
        velocity = [(np.zeros_like(w), np.zeros_like(b)) for w, b in layers]
        losses = []
        for _ in range(self.n_epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                batch = order[start : start + self.batch_size]
                batch_weights = weights_per_row[batch] / weights_per_row[batch].sum()
                _, gradients = self._loss_and_gradients(
                    inputs[batch], labels[batch], batch_weights, layers
                )
                updated_layers, updated_velocity = [], []
                for (weights, bias), (v_w, v_b), (g_w, g_b) in zip(
                    layers, velocity, gradients, strict=True
                ):
                    v_w = self.momentum * v_w - self.learning_rate * g_w
                    v_b = self.momentum * v_b - self.learning_rate * g_b
                    updated_layers.append((weights + v_w, bias + v_b))
                    updated_velocity.append((v_w, v_b))
                layers, velocity = updated_layers, updated_velocity
            epoch_loss, _ = self._loss_and_gradients(
                inputs, labels, weights_per_row / weights_per_row.sum(), layers
            )
            losses.append(epoch_loss)

        self.weights_ = [weights for weights, _ in layers]
        self.biases_ = [bias for _, bias in layers]
        self.loss_history_ = np.asarray(losses)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = inputs.shape[1]
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities, column 0 for class 0 and column 1 for class 1."""
        check_is_fitted(self, "weights_")
        inputs = check_features(features)
        check_n_features(inputs, self.n_features_in_)
        layers = list(zip(self.weights_, self.biases_, strict=True))
        _, scores = self._forward(inputs, layers)
        positive = sigmoid(scores)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return 1 where the probability of class 1 is at least ``threshold``."""
        return (self.predict_proba(features)[:, 1] >= self.threshold).astype(np.int64)

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return accuracy on the given data."""
        return accuracy_score(np.asarray(targets), self.predict(features))
