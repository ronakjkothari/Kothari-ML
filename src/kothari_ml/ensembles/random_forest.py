"""Random forest classifier: many randomized trees that vote."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import (
    check_features,
    check_is_fitted,
    check_n_features,
    check_positive_int,
    check_targets,
)
from kothari_ml.metrics import accuracy_score
from kothari_ml.trees import DecisionTreeClassifier


class RandomForestClassifier:
    """Average the votes of many decision trees, each grown a little differently.

    One deep tree fits its training data closely, so a slightly different
    sample would give a very different tree (high variance). A forest makes
    its trees different on purpose and averages them, which cancels much of
    that variance:

    1. **Bagging.** Each tree trains on a bootstrap sample: ``n`` rows drawn
       with replacement, so some rows repeat and about a third are left out.
    2. **Random features.** Each split considers only a random subset of the
       features (``sqrt(n_features)`` by default), so one strong feature
       does not dominate every tree.

    The forest's probability for a class is the average of the trees'
    probabilities.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    criterion : {"gini", "entropy"}, default="gini"
        Impurity measure for each tree.
    max_depth : int, optional
        Deepest level allowed in each tree.
    min_samples_split : int, default=2
        Fewest rows a node needs before it may be split.
    min_samples_leaf : int, default=1
        Fewest rows allowed in a leaf.
    max_features : int, float, "sqrt" or None, default="sqrt"
        Features to consider at each split.
    bootstrap : bool, default=True
        Whether each tree trains on a bootstrap sample (``False`` uses every row).
    random_state : int, optional
        Seed that makes the whole forest reproducible.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        The fitted trees.
    classes_ : numpy.ndarray
        Sorted class labels.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Average of the trees' feature importances.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        criterion: Literal["gini", "entropy"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | Literal["sqrt"] | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = check_positive_int(n_estimators, "n_estimators")
        self.bootstrap = bool(bootstrap)
        self.random_state = random_state
        self.tree_settings = {
            "criterion": criterion,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
        }
        # Build one tree now so bad tree settings fail immediately.
        DecisionTreeClassifier(**self.tree_settings)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow ``n_estimators`` randomized trees.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs.
        targets : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        RandomForestClassifier
            The fitted forest.
        """
        inputs = check_features(features)
        check_targets(targets, inputs.shape[0])
        labels = np.asarray(targets)
        self.classes_ = np.unique(labels)
        rng = np.random.default_rng(self.random_state)
        n_samples = inputs.shape[0]

        self.estimators_ = []
        for _ in range(self.n_estimators):
            if self.bootstrap:
                rows = rng.integers(0, n_samples, size=n_samples)
            else:
                rows = np.arange(n_samples)
            tree = DecisionTreeClassifier(
                **self.tree_settings, random_state=int(rng.integers(2**31))
            )
            self.estimators_.append(tree.fit(inputs[rows], labels[rows]))

        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in self.estimators_], axis=0
        )
        self.n_features_in_ = inputs.shape[1]
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the trees' average class probabilities, one column per class."""
        check_is_fitted(self, "estimators_")
        inputs = check_features(features)
        check_n_features(inputs, self.n_features_in_)
        total = np.zeros((inputs.shape[0], self.classes_.size))
        for tree in self.estimators_:
            # A bootstrap sample can miss a rare class, so line up the columns.
            columns = np.searchsorted(self.classes_, tree.classes_)
            total[:, columns] += tree.predict_proba(inputs)
        return total / self.n_estimators

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the class with the highest average probability."""
        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return accuracy on the given data."""
        return accuracy_score(np.asarray(targets), self.predict(features))
