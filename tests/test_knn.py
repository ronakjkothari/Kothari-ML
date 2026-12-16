"""Tests for the k-nearest neighbors models."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier as SklearnKNNClassifier
from sklearn.neighbors import KNeighborsRegressor as SklearnKNNRegressor

from kothari_ml._validation import NotFittedError
from kothari_ml.neighbors import KNeighborsClassifier, KNeighborsRegressor

RNG = np.random.default_rng(0)
TRAIN = RNG.normal(size=(200, 3))
TEST = RNG.normal(size=(2_500, 3))  # more than one distance chunk
LABELS = (TRAIN[:, 0] + TRAIN[:, 1] > 0).astype(int)
VALUES = TRAIN @ np.array([1.0, 2.0, -1.0])


def test_hand_computed_neighbors():
    train = np.array([[0.0], [1.0], [10.0]])
    model = KNeighborsClassifier(n_neighbors=2).fit(train, [0, 0, 1])
    distances, indices = model.kneighbors(np.array([[0.4]]))
    np.testing.assert_allclose(distances, [[0.4, 0.6]])
    np.testing.assert_array_equal(indices, [[0, 1]])
    assert model.predict(np.array([[0.4]]))[0] == 0


def test_regressor_hand_computed_average():
    model = KNeighborsRegressor(n_neighbors=2).fit(
        [[0.0], [1.0], [10.0]], [2.0, 4.0, 100.0]
    )
    assert model.predict([[0.4]])[0] == pytest.approx(3.0)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classifier_matches_scikit_learn(weights):
    ours = KNeighborsClassifier(n_neighbors=7, weights=weights).fit(TRAIN, LABELS)
    theirs = SklearnKNNClassifier(n_neighbors=7, weights=weights).fit(TRAIN, LABELS)
    np.testing.assert_allclose(ours.predict_proba(TEST), theirs.predict_proba(TEST))
    np.testing.assert_array_equal(ours.predict(TEST), theirs.predict(TEST))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_regressor_matches_scikit_learn(weights):
    ours = KNeighborsRegressor(n_neighbors=5, weights=weights).fit(TRAIN, VALUES)
    theirs = SklearnKNNRegressor(n_neighbors=5, weights=weights).fit(TRAIN, VALUES)
    np.testing.assert_allclose(ours.predict(TEST), theirs.predict(TEST))


def test_distance_weights_give_exact_match_all_the_weight():
    model = KNeighborsRegressor(n_neighbors=3, weights="distance")
    model.fit([[0.0], [1.0], [2.0]], [5.0, 50.0, 500.0])
    assert model.predict([[1.0]])[0] == pytest.approx(50.0)


def test_one_neighbor_memorizes_training_data():
    model = KNeighborsClassifier(n_neighbors=1).fit(TRAIN, LABELS)
    assert model.score(TRAIN, LABELS) == 1.0


def test_keeps_original_label_type():
    model = KNeighborsClassifier(n_neighbors=1).fit([[0.0], [1.0]], [0, 1])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert model.predict([[0.9]]).dtype.kind == "i"


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        KNeighborsClassifier().predict(TEST)


def test_too_many_neighbors_is_rejected():
    with pytest.raises(ValueError, match="cannot exceed"):
        KNeighborsClassifier(n_neighbors=5).fit(TRAIN[:3], LABELS[:3])


@pytest.mark.parametrize(
    ("settings", "message"),
    [({"n_neighbors": 0}, "n_neighbors"), ({"weights": "nearest"}, "weights")],
)
def test_invalid_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        KNeighborsClassifier(**settings)
