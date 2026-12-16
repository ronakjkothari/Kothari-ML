"""Tests for MLPClassifier."""

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier as SklearnMLP

from kothari_ml._validation import NotFittedError
from kothari_ml.linear_models import LogisticRegression
from kothari_ml.neural_networks import MLPClassifier, relu

RNG = np.random.default_rng(0)
# Points inside a circle are class 1: no straight line can separate them.
CIRCLE = RNG.uniform(-1, 1, size=(600, 2))
INSIDE = (np.sum(CIRCLE**2, axis=1) < 0.4).astype(int)


def test_relu_by_hand():
    np.testing.assert_array_equal(relu(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])


@pytest.mark.parametrize("hidden", [(4,), (5, 3)])
@pytest.mark.parametrize("l2_penalty", [0.0, 0.1])
def test_backpropagation_matches_finite_differences(hidden, l2_penalty):
    # Nudge each weight up and down by a tiny amount and measure how the
    # loss changes; backpropagation must give the same slope.
    model = MLPClassifier(hidden_layer_sizes=hidden, l2_penalty=l2_penalty)
    rng = np.random.default_rng(1)
    inputs, labels = rng.normal(size=(12, 3)), rng.integers(0, 2, 12).astype(float)
    row_weights = np.full(12, 1 / 12)
    layers = model._initial_layers(3, rng)
    for layer in layers:  # nonzero biases so every gradient path is exercised
        layer[1][:] = rng.normal(0, 0.1, layer[1].shape)
    _, gradients = model._loss_and_gradients(inputs, labels, row_weights, layers)

    step = 1e-6
    for layer_index, (weights, bias) in enumerate(layers):
        for parameter, gradient in (
            (weights, gradients[layer_index][0]),
            (bias, gradients[layer_index][1]),
        ):
            for position in np.ndindex(parameter.shape):
                original = parameter[position]
                parameter[position] = original + step
                loss_up, _ = model._loss_and_gradients(
                    inputs, labels, row_weights, layers
                )
                parameter[position] = original - step
                loss_down, _ = model._loss_and_gradients(
                    inputs, labels, row_weights, layers
                )
                parameter[position] = original
                numeric = (loss_up - loss_down) / (2 * step)
                assert gradient[position] == pytest.approx(numeric, abs=1e-6)


def test_learns_a_curved_boundary_that_logistic_regression_cannot():
    network = MLPClassifier(hidden_layer_sizes=(16,), n_epochs=200, random_state=0)
    network.fit(CIRCLE, INSIDE)
    linear = LogisticRegression().fit(CIRCLE, INSIDE)
    assert network.score(CIRCLE, INSIDE) > 0.95
    assert linear.score(CIRCLE, INSIDE) < 0.75


def test_comparable_to_scikit_learn():
    ours = MLPClassifier(hidden_layer_sizes=(16,), n_epochs=200, random_state=0)
    theirs = SklearnMLP(hidden_layer_sizes=(16,), max_iter=2_000, random_state=0)
    ours.fit(CIRCLE, INSIDE)
    theirs.fit(CIRCLE, INSIDE)
    assert ours.score(CIRCLE, INSIDE) == pytest.approx(
        theirs.score(CIRCLE, INSIDE), abs=0.04
    )


def test_same_seed_same_network():
    first = MLPClassifier(n_epochs=5, random_state=2).fit(CIRCLE, INSIDE)
    second = MLPClassifier(n_epochs=5, random_state=2).fit(CIRCLE, INSIDE)
    np.testing.assert_allclose(
        first.predict_proba(CIRCLE), second.predict_proba(CIRCLE)
    )


def test_loss_falls_and_shapes_are_right():
    model = MLPClassifier(hidden_layer_sizes=(8, 4), n_epochs=30, random_state=0)
    model.fit(CIRCLE, INSIDE)
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert [w.shape for w in model.weights_] == [(2, 8), (8, 4), (4, 1)]
    probabilities = model.predict_proba(CIRCLE)
    assert probabilities.shape == (600, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        MLPClassifier().predict(CIRCLE)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"hidden_layer_sizes": ()}, "at least one layer"),
        ({"hidden_layer_sizes": (0,)}, "hidden layer size"),
        ({"momentum": 1.0}, "momentum"),
        ({"batch_size": 0}, "batch_size"),
        ({"learning_rate": -1}, "learning_rate"),
    ],
)
def test_invalid_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        MLPClassifier(**settings)
