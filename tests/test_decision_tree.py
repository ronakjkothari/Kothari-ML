"""Tests for the classification and regression trees."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SklearnTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SklearnTreeRegressor

from kothari_ml._validation import NotFittedError
from kothari_ml.trees import DecisionTreeClassifier, DecisionTreeRegressor

RNG = np.random.default_rng(0)
FEATURES = RNG.normal(size=(300, 4))
LABELS = ((FEATURES[:, 0] > 0.3) ^ (FEATURES[:, 1] < -0.2)).astype(int)
VALUES = np.sin(2 * FEATURES[:, 0]) + 0.5 * FEATURES[:, 2] + RNG.normal(0, 0.1, 300)
TEST = RNG.normal(size=(500, 4))


def test_hand_computed_gini_split():
    # Labels switch from 0 to 1 between x = 2 and x = 3, so the best
    # question is "x <= 2.5" and both children are pure.
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    tree = DecisionTreeClassifier().fit(features, [0, 0, 1, 1])
    assert tree.threshold_[0] == pytest.approx(2.5)
    assert tree.n_leaves_ == 2 and tree.depth_ == 1
    # Root Gini is 1 - (0.5^2 + 0.5^2) = 0.5; children are pure (0).
    assert tree.impurity_[0] == pytest.approx(0.5)
    np.testing.assert_allclose(tree.impurity_[1:], 0.0)


def test_hand_computed_regression_split():
    tree = DecisionTreeRegressor(max_depth=1).fit(
        [[1.0], [2.0], [10.0], [11.0]], [1, 1, 5, 7]
    )
    assert tree.threshold_[0] == pytest.approx(6.0)
    np.testing.assert_allclose(tree.predict([[0.0], [20.0]]), [1.0, 6.0])


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("max_depth", [1, 3, 6])
def test_classifier_matches_scikit_learn(criterion, max_depth):
    # min_samples_leaf=5 avoids tiny nodes where two splits tie exactly,
    # since each library breaks ties in its own random order.
    ours = DecisionTreeClassifier(
        criterion=criterion, max_depth=max_depth, min_samples_leaf=5
    ).fit(FEATURES, LABELS)
    theirs = SklearnTreeClassifier(
        criterion=criterion, max_depth=max_depth, min_samples_leaf=5, random_state=0
    ).fit(FEATURES, LABELS)
    np.testing.assert_allclose(ours.predict_proba(TEST), theirs.predict_proba(TEST))
    assert ours.n_leaves_ == theirs.get_n_leaves()


@pytest.mark.parametrize("max_depth", [1, 3, 5])
def test_regressor_matches_scikit_learn(max_depth):
    ours = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=3).fit(
        FEATURES, VALUES
    )
    theirs = SklearnTreeRegressor(
        max_depth=max_depth, min_samples_leaf=3, random_state=0
    ).fit(FEATURES, VALUES)
    np.testing.assert_allclose(ours.predict(TEST), theirs.predict(TEST))
    np.testing.assert_allclose(
        ours.feature_importances_, theirs.feature_importances_, atol=1e-10
    )


def test_unlimited_tree_memorizes_training_data():
    tree = DecisionTreeClassifier().fit(FEATURES, LABELS)
    assert tree.score(FEATURES, LABELS) == 1.0


def test_stopping_rules_are_respected():
    tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20).fit(FEATURES, VALUES)
    assert tree.depth_ <= 4
    leaves = tree.feature_ == -1
    assert tree.n_node_samples_[leaves].min() >= 20


def test_same_seed_same_tree_with_random_features():
    first = DecisionTreeClassifier(max_features="sqrt", random_state=4).fit(
        FEATURES, LABELS
    )
    second = DecisionTreeClassifier(max_features="sqrt", random_state=4).fit(
        FEATURES, LABELS
    )
    np.testing.assert_array_equal(first.feature_, second.feature_)
    np.testing.assert_array_equal(first.predict(TEST), second.predict(TEST))


def test_constant_feature_cannot_split():
    tree = DecisionTreeClassifier().fit(np.ones((4, 1)), [0, 1, 0, 1])
    assert tree.n_leaves_ == 1
    np.testing.assert_allclose(tree.predict_proba([[1.0]]), [[0.5, 0.5]])


def test_feature_importances_sum_to_one_and_find_the_signal():
    tree = DecisionTreeClassifier(max_depth=4).fit(FEATURES, LABELS)
    assert tree.feature_importances_.sum() == pytest.approx(1.0)
    # Only features 0 and 1 drive the labels.
    assert tree.feature_importances_[:2].sum() > 0.8


def test_to_text_describes_the_rules():
    tree = DecisionTreeClassifier(max_depth=1).fit(
        [[1.0], [2.0], [3.0], [4.0]], [0, 0, 1, 1]
    )
    text = tree.to_text(feature_names=["limit"])
    assert "limit <= 2.5" in text and "class 1" in text


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        DecisionTreeRegressor().predict(TEST)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"max_depth": 0}, "max_depth"),
        ({"min_samples_leaf": 0}, "min_samples_leaf"),
        ({"min_samples_split": 1}, "min_samples_split"),
        ({"max_features": 1.5}, "max_features"),
        ({"max_features": "log"}, "max_features"),
        ({"criterion": "mse"}, "criterion"),
    ],
)
def test_invalid_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        DecisionTreeClassifier(**settings)
