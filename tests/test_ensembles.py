"""Tests for RandomForestClassifier and GradientBoostingRegressor."""

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor as SklearnBoosting

from kothari_ml._validation import NotFittedError
from kothari_ml.ensembles import GradientBoostingRegressor, RandomForestClassifier
from kothari_ml.metrics import mean_squared_error
from kothari_ml.trees import DecisionTreeClassifier

RNG = np.random.default_rng(0)
FEATURES = RNG.normal(size=(400, 5))
LABELS = (FEATURES[:, 0] + FEATURES[:, 1] ** 2 + RNG.normal(0, 0.7, 400) > 1).astype(
    int
)
VALUES = np.sin(2 * FEATURES[:, 0]) + FEATURES[:, 1] ** 2 + RNG.normal(0, 0.2, 400)
TEST = RNG.normal(size=(400, 5))
TEST_LABELS = (TEST[:, 0] + TEST[:, 1] ** 2 + RNG.normal(0, 0.7, 400) > 1).astype(int)
TEST_VALUES = np.sin(2 * TEST[:, 0]) + TEST[:, 1] ** 2 + RNG.normal(0, 0.2, 400)


def test_forest_of_one_unbagged_full_tree_memorizes_like_a_tree():
    # Without bagging or random features, the forest is one ordinary deep tree.
    forest = RandomForestClassifier(
        n_estimators=1, bootstrap=False, max_features=None, random_state=0
    ).fit(FEATURES, LABELS)
    assert forest.score(FEATURES, LABELS) == 1.0
    tree = forest.estimators_[0]
    assert tree.n_leaves_ == DecisionTreeClassifier().fit(FEATURES, LABELS).n_leaves_


def test_forest_beats_a_single_deep_tree_on_new_data():
    tree = DecisionTreeClassifier(random_state=0).fit(FEATURES, LABELS)
    forest = RandomForestClassifier(n_estimators=60, random_state=0).fit(
        FEATURES, LABELS
    )
    assert forest.score(TEST, TEST_LABELS) > tree.score(TEST, TEST_LABELS)


def test_forest_is_reproducible_with_a_seed():
    first = RandomForestClassifier(n_estimators=10, random_state=1).fit(
        FEATURES, LABELS
    )
    second = RandomForestClassifier(n_estimators=10, random_state=1).fit(
        FEATURES, LABELS
    )
    np.testing.assert_allclose(first.predict_proba(TEST), second.predict_proba(TEST))


def test_forest_probabilities_are_valid():
    forest = RandomForestClassifier(n_estimators=15, random_state=0).fit(
        FEATURES, LABELS
    )
    probabilities = forest.predict_proba(TEST)
    assert probabilities.shape == (400, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert forest.feature_importances_.sum() == pytest.approx(1.0)


def test_forest_handles_a_class_missing_from_a_bootstrap_sample():
    labels = np.zeros(400, dtype=int)
    labels[0] = 1  # one rare row is left out of many bootstrap samples
    forest = RandomForestClassifier(n_estimators=20, random_state=0).fit(
        FEATURES, labels
    )
    assert forest.predict_proba(TEST).shape == (400, 2)


def test_boosting_matches_scikit_learn():
    # After many rounds the residuals produce exact ties between splits, which
    # each library breaks differently, so compare the first 20 rounds.
    ours = GradientBoostingRegressor(n_estimators=20, learning_rate=0.1, max_depth=2)
    ours.fit(FEATURES, VALUES)
    theirs = SklearnBoosting(
        n_estimators=20, learning_rate=0.1, max_depth=2, random_state=0
    ).fit(FEATURES, VALUES)
    np.testing.assert_allclose(ours.predict(TEST), theirs.predict(TEST), atol=1e-8)


def test_boosting_training_loss_falls_with_each_tree():
    model = GradientBoostingRegressor(n_estimators=40).fit(FEATURES, VALUES)
    assert np.all(np.diff(model.train_loss_) <= 1e-12)
    assert model.init_ == pytest.approx(VALUES.mean())


def test_staged_predict_ends_at_predict():
    model = GradientBoostingRegressor(n_estimators=15).fit(FEATURES, VALUES)
    stages = list(model.staged_predict(TEST))
    assert len(stages) == 15
    np.testing.assert_allclose(stages[-1], model.predict(TEST))


def test_boosting_beats_predicting_the_average():
    model = GradientBoostingRegressor(n_estimators=100).fit(FEATURES, VALUES)
    baseline = mean_squared_error(TEST_VALUES, np.full(400, VALUES.mean()))
    assert mean_squared_error(TEST_VALUES, model.predict(TEST)) < 0.5 * baseline


def test_subsampled_boosting_is_reproducible():
    first = GradientBoostingRegressor(subsample=0.5, random_state=3).fit(
        FEATURES, VALUES
    )
    second = GradientBoostingRegressor(subsample=0.5, random_state=3).fit(
        FEATURES, VALUES
    )
    np.testing.assert_allclose(first.predict(TEST), second.predict(TEST))


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        RandomForestClassifier().predict(TEST)
    with pytest.raises(NotFittedError):
        GradientBoostingRegressor().predict(TEST)


@pytest.mark.parametrize(
    ("model", "settings", "message"),
    [
        (RandomForestClassifier, {"n_estimators": 0}, "n_estimators"),
        (RandomForestClassifier, {"max_depth": 0}, "max_depth"),
        (GradientBoostingRegressor, {"learning_rate": 0}, "learning_rate"),
        (GradientBoostingRegressor, {"subsample": 0}, "subsample"),
    ],
)
def test_invalid_settings_are_rejected(model, settings, message):
    with pytest.raises(ValueError, match=message):
        model(**settings)
