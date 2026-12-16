"""Tests for StandardScaler and the shared input checks."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler as SklearnScaler

from kothari_ml._validation import NotFittedError
from kothari_ml.preprocessing import StandardScaler


def test_hand_computed_example():
    # Column 1 has mean 2 and std sqrt(2/3); column 2 is constant.
    data = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    scaled = StandardScaler().fit_transform(data)
    np.testing.assert_allclose(scaled[:, 0], np.array([-1, 0, 1]) / np.sqrt(2 / 3))
    # A constant column becomes all zeros instead of dividing by zero.
    np.testing.assert_allclose(scaled[:, 1], 0.0)


def test_matches_scikit_learn():
    rng = np.random.default_rng(0)
    train, test = rng.normal(5, 3, (50, 4)), rng.normal(5, 3, (10, 4))
    ours = StandardScaler().fit(train)
    theirs = SklearnScaler().fit(train)
    np.testing.assert_allclose(ours.transform(test), theirs.transform(test))


def test_inverse_transform_round_trips():
    data = np.random.default_rng(1).normal(size=(20, 3))
    scaler = StandardScaler().fit(data)
    np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(data)), data)


def test_uses_training_statistics_only():
    # Training mean is 1 and std is 1, so a new value of 100 becomes 99,
    # even though 100 would change the mean if it were in the training data.
    scaler = StandardScaler().fit(np.array([[0.0], [2.0]]))
    np.testing.assert_allclose(scaler.transform(np.array([[100.0]])), [[99.0]])


def test_unfitted_scaler_raises():
    with pytest.raises(NotFittedError):
        StandardScaler().transform(np.ones((2, 2)))


@pytest.mark.parametrize(
    ("bad_input", "message"),
    [
        (np.ones(3), "2D"),
        (np.ones((0, 2)), "at least one row"),
        (np.array([[1.0, np.nan]]), "NaN"),
        (np.array([["a", "b"]]), "only numbers"),
    ],
)
def test_invalid_inputs_are_rejected(bad_input, message):
    with pytest.raises(ValueError, match=message):
        StandardScaler().fit(bad_input)


def test_wrong_number_of_features_is_rejected():
    scaler = StandardScaler().fit(np.ones((3, 2)))
    with pytest.raises(ValueError, match="2 features"):
        scaler.transform(np.ones((3, 3)))
