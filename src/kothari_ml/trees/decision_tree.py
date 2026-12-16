"""Classification and regression trees (CART)."""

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
from kothari_ml.metrics import accuracy_score, r2_score

_LEAF = -1


class _BaseDecisionTree:
    """Shared tree-growing logic. Subclasses decide how to score a split.

    A tree asks a series of yes/no questions of the form "is feature j at most
    t?". To grow it, start with every training row in one node and, at each
    node, try every feature and every threshold between two neighboring
    values. Keep the question that leaves the two child nodes the most
    homogeneous (lowest weighted impurity), then repeat inside each child
    until a stopping rule is hit.
    """

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | Literal["sqrt"] | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = (
            None if max_depth is None else check_positive_int(max_depth, "max_depth")
        )
        self.min_samples_split = check_positive_int(
            min_samples_split, "min_samples_split", minimum=2
        )
        self.min_samples_leaf = check_positive_int(min_samples_leaf, "min_samples_leaf")
        if isinstance(max_features, float) and not 0.0 < max_features <= 1.0:
            raise ValueError(
                f"a float max_features must be in (0, 1], got {max_features}"
            )
        if isinstance(max_features, str) and max_features != "sqrt":
            raise ValueError(
                f"max_features must be 'sqrt', a number or None, got {max_features!r}"
            )
        if isinstance(max_features, int) and not isinstance(max_features, bool):
            check_positive_int(max_features, "max_features")
        self.max_features = max_features
        self.random_state = random_state

    # --- pieces each subclass provides -----------------------------------

    def _encode_targets(self, targets: ArrayLike, n_samples: int) -> NDArray:
        raise NotImplementedError

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        raise NotImplementedError

    def _node_impurity(self, targets: NDArray) -> float:
        raise NotImplementedError

    def _child_impurities(self, sorted_targets: NDArray) -> NDArray[np.float64]:
        """Weighted impurity of the two children for every possible cut.

        Entry ``i`` is for putting the first ``i + 1`` sorted rows on the left.
        """
        raise NotImplementedError

    # --- growing the tree ------------------------------------------------

    def _n_features_to_try(self, n_features: int) -> int:
        if self.max_features is None:
            return n_features
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if isinstance(self.max_features, float):
            return max(1, int(self.max_features * n_features))
        return min(int(self.max_features), n_features)

    def _best_split(
        self,
        inputs: NDArray[np.float64],
        targets: NDArray,
        rows: NDArray[np.intp],
        candidate_features: NDArray[np.intp],
        parent_impurity: float,
    ) -> tuple[int, float, float] | None:
        """Return ``(feature, threshold, impurity_decrease)`` or ``None``."""
        best: tuple[int, float, float] | None = None
        n_rows = rows.size
        left_sizes = np.arange(1, n_rows)
        size_ok = (left_sizes >= self.min_samples_leaf) & (
            n_rows - left_sizes >= self.min_samples_leaf
        )
        for feature in candidate_features:
            values = inputs[rows, feature]
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            # A cut is only possible between two different values.
            allowed = size_ok & (sorted_values[:-1] < sorted_values[1:])
            if not allowed.any():
                continue
            impurities = self._child_impurities(targets[rows][order])
            impurities = np.where(allowed, impurities, np.inf)
            cut = int(np.argmin(impurities))
            decrease = parent_impurity - impurities[cut]
            if decrease > 1e-12 and (best is None or decrease > best[2]):
                low, high = sorted_values[cut], sorted_values[cut + 1]
                threshold = low + (high - low) / 2.0
                if threshold >= high:  # guard against rounding
                    threshold = low
                best = (int(feature), float(threshold), float(decrease))
        return best

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the tree on training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training inputs.
        targets : array-like of shape (n_samples,)
            Labels (classifier) or values (regressor).

        Returns
        -------
        Self
            The fitted tree.
        """
        inputs = check_features(features)
        encoded = self._encode_targets(targets, inputs.shape[0])
        n_samples, n_features = inputs.shape
        rng = np.random.default_rng(self.random_state)
        n_to_try = self._n_features_to_try(n_features)

        feature_of: list[int] = []
        threshold_of: list[float] = []
        left_of: list[int] = []
        right_of: list[int] = []
        values: list[NDArray[np.float64]] = []
        impurities: list[float] = []
        sizes: list[int] = []
        importances = np.zeros(n_features)

        def add_node(rows: NDArray[np.intp]) -> int:
            feature_of.append(_LEAF)
            threshold_of.append(np.nan)
            left_of.append(_LEAF)
            right_of.append(_LEAF)
            values.append(self._node_value(encoded[rows]))
            impurities.append(self._node_impurity(encoded[rows]))
            sizes.append(rows.size)
            return len(sizes) - 1

        root = add_node(np.arange(n_samples))
        stack = [(root, np.arange(n_samples), 0)]
        max_depth_reached = 0
        while stack:
            node, rows, depth = stack.pop()
            max_depth_reached = max(max_depth_reached, depth)
            stop = (
                (self.max_depth is not None and depth >= self.max_depth)
                or rows.size < self.min_samples_split
                or rows.size < 2 * self.min_samples_leaf
                or impurities[node] <= 1e-12
            )
            if stop:
                continue
            candidates = rng.permutation(n_features)[:n_to_try]
            split = self._best_split(
                inputs, encoded, rows, candidates, impurities[node]
            )
            if split is None:
                continue
            feature, threshold, decrease = split
            goes_left = inputs[rows, feature] <= threshold
            left = add_node(rows[goes_left])
            right = add_node(rows[~goes_left])
            feature_of[node], threshold_of[node] = feature, threshold
            left_of[node], right_of[node] = left, right
            # Importance = how much this split reduced impurity, weighted by rows.
            importances[feature] += rows.size * decrease
            stack.append((right, rows[~goes_left], depth + 1))
            stack.append((left, rows[goes_left], depth + 1))

        self.feature_ = np.asarray(feature_of)
        self.threshold_ = np.asarray(threshold_of)
        self.children_left_ = np.asarray(left_of)
        self.children_right_ = np.asarray(right_of)
        self.value_ = np.asarray(values)
        self.impurity_ = np.asarray(impurities)
        self.n_node_samples_ = np.asarray(sizes)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_leaves_ = int(np.sum(self.feature_ == _LEAF))
        self.depth_ = max_depth_reached
        self.n_features_in_ = n_features
        return self

    def apply(self, features: ArrayLike) -> NDArray[np.intp]:
        """Return the leaf that each row lands in.

        All rows move down the tree together, one level per loop.
        """
        check_is_fitted(self, "feature_")
        inputs = check_features(features)
        check_n_features(inputs, self.n_features_in_)
        node = np.zeros(inputs.shape[0], dtype=np.intp)
        active = self.feature_[node] != _LEAF
        while active.any():
            rows = np.flatnonzero(active)
            current = node[rows]
            goes_left = inputs[rows, self.feature_[current]] <= self.threshold_[current]
            node[rows] = np.where(
                goes_left, self.children_left_[current], self.children_right_[current]
            )
            active = self.feature_[node] != _LEAF
        return node

    def to_text(self, feature_names: list[str] | None = None, decimals: int = 2) -> str:
        """Describe the fitted tree as indented if/else rules."""
        check_is_fitted(self, "feature_")
        names = feature_names or [f"feature_{j}" for j in range(self.n_features_in_)]
        lines: list[str] = []

        def describe(node: int, indent: int) -> None:
            pad = "|   " * indent
            if self.feature_[node] == _LEAF:
                lines.append(f"{pad}|-- {self._describe_leaf(node, decimals)}")
                return
            name, cut = (
                names[self.feature_[node]],
                round(self.threshold_[node], decimals),
            )
            lines.append(f"{pad}|-- {name} <= {cut}")
            describe(int(self.children_left_[node]), indent + 1)
            lines.append(f"{pad}|-- {name} >  {cut}")
            describe(int(self.children_right_[node]), indent + 1)

        describe(0, 0)
        return "\n".join(lines)

    def _describe_leaf(self, node: int, decimals: int) -> str:
        raise NotImplementedError


class DecisionTreeClassifier(_BaseDecisionTree):
    """Classification tree that splits to reduce Gini impurity or entropy.

    For a node whose class shares are ``p_k``, Gini impurity is
    ``1 - sum_k p_k^2`` (the chance two random rows from the node disagree) and
    entropy is ``-sum_k p_k log2 p_k``. Both are 0 for a pure node. A split's
    score is the children's impurity weighted by their share of the rows.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        Impurity measure.
    max_depth : int, optional
        Deepest level allowed. ``None`` grows until leaves are pure, which
        usually memorizes the training data.
    min_samples_split : int, default=2
        Fewest rows a node needs before it may be split.
    min_samples_leaf : int, default=1
        Fewest rows allowed in a leaf.
    max_features : int, float, "sqrt" or None, default=None
        Number (int), fraction (float) or ``sqrt(n_features)`` of randomly
        chosen features to consider at each split. ``None`` tries them all.
        Random forests use this to make their trees different.
    random_state : int, optional
        Seed for the feature order, used to break ties and pick features.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Sorted class labels.
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Share of the total impurity reduction that came from each feature.
    n_leaves_, depth_ : int
        Size of the fitted tree.
    feature_, threshold_, children_left_, children_right_, value_ : numpy.ndarray
        The tree, stored one entry per node. Leaves have ``feature_ == -1``.
    """

    def __init__(
        self,
        *,
        criterion: Literal["gini", "entropy"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | Literal["sqrt"] | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
        )
        if criterion not in ("gini", "entropy"):
            raise ValueError(
                f"criterion must be 'gini' or 'entropy', got {criterion!r}"
            )
        self.criterion = criterion

    def _encode_targets(self, targets: ArrayLike, n_samples: int) -> NDArray:
        check_targets(targets, n_samples)
        self.classes_, encoded = np.unique(np.asarray(targets), return_inverse=True)
        return encoded

    def _impurity_from_shares(self, shares: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.criterion == "gini":
            return 1.0 - np.sum(shares**2, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(shares > 0, shares * np.log2(shares), 0.0)
        return -np.sum(terms, axis=-1)

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        counts = np.bincount(targets, minlength=self.classes_.size)
        return counts / counts.sum()

    def _node_impurity(self, targets: NDArray) -> float:
        return float(self._impurity_from_shares(self._node_value(targets)))

    def _child_impurities(self, sorted_targets: NDArray) -> NDArray[np.float64]:
        n_rows = sorted_targets.size
        one_hot = np.eye(self.classes_.size)[sorted_targets]
        left_counts = np.cumsum(one_hot, axis=0)[:-1]
        right_counts = left_counts[-1] + one_hot[-1] - left_counts
        left_sizes = np.arange(1, n_rows)[:, None]
        right_sizes = n_rows - left_sizes
        left = self._impurity_from_shares(left_counts / left_sizes)
        right = self._impurity_from_shares(right_counts / right_sizes)
        return (left_sizes[:, 0] * left + right_sizes[:, 0] * right) / n_rows

    def _describe_leaf(self, node: int, decimals: int) -> str:
        shares = self.value_[node]
        label = self.classes_[int(np.argmax(shares))]
        rounded = np.round(shares, decimals).tolist()
        return f"class {label} ({rounded}, n={self.n_node_samples_[node]})"

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the class shares in each row's leaf, one column per class."""
        leaves = self.apply(features)
        return self.value_[leaves]

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the most common class in each row's leaf."""
        return self.classes_[np.argmax(self.predict_proba(features), axis=1)]

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return accuracy on the given data."""
        return accuracy_score(np.asarray(targets), self.predict(features))


class DecisionTreeRegressor(_BaseDecisionTree):
    """Regression tree that splits to reduce squared error.

    A node's impurity is the mean squared distance of its targets from their
    average, and its prediction is that average. A split's score is the
    children's squared error weighted by their share of the rows.

    Parameters
    ----------
    max_depth : int, optional
        Deepest level allowed.
    min_samples_split : int, default=2
        Fewest rows a node needs before it may be split.
    min_samples_leaf : int, default=1
        Fewest rows allowed in a leaf.
    max_features : int, float, "sqrt" or None, default=None
        Features to consider at each split, as in ``DecisionTreeClassifier``.
    random_state : int, optional
        Seed for the feature order.

    Attributes
    ----------
    feature_importances_ : numpy.ndarray of shape (n_features,)
        Share of the total squared-error reduction from each feature.
    n_leaves_, depth_ : int
        Size of the fitted tree.
    """

    def _encode_targets(self, targets: ArrayLike, n_samples: int) -> NDArray:
        return check_targets(targets, n_samples)

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        return np.array([targets.mean()])

    def _node_impurity(self, targets: NDArray) -> float:
        return float(np.mean((targets - targets.mean()) ** 2))

    def _child_impurities(self, sorted_targets: NDArray) -> NDArray[np.float64]:
        n_rows = sorted_targets.size
        sums = np.cumsum(sorted_targets)[:-1]
        squares = np.cumsum(sorted_targets**2)[:-1]
        total_sum, total_squares = sorted_targets.sum(), np.sum(sorted_targets**2)
        left_sizes = np.arange(1, n_rows)
        right_sizes = n_rows - left_sizes
        # Sum of squared errors = sum(y^2) - (sum y)^2 / n, for each side.
        left_error = squares - sums**2 / left_sizes
        right_error = (total_squares - squares) - (total_sum - sums) ** 2 / right_sizes
        return (left_error + right_error) / n_rows

    def _describe_leaf(self, node: int, decimals: int) -> str:
        value = round(float(self.value_[node, 0]), decimals)
        return f"value {value} (n={self.n_node_samples_[node]})"

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the average training target in each row's leaf."""
        leaves = self.apply(features)
        return self.value_[leaves, 0]

    def score(self, features: ArrayLike, targets: ArrayLike) -> float:
        """Return R^2 on the given data."""
        return r2_score(np.asarray(targets, dtype=float), self.predict(features))
