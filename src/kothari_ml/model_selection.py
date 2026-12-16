"""Reproducible ways to split data for training, tuning and testing."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kothari_ml._validation import check_positive_int


def _take(data: ArrayLike, rows: NDArray[np.intp]) -> ArrayLike:
    """Select rows, keeping pandas objects as pandas objects."""
    if hasattr(data, "iloc"):
        return data.iloc[rows]
    return np.asarray(data)[rows]


def _shuffled_indices(
    n_samples: int, rng: np.random.Generator, stratify: ArrayLike | None
) -> list[NDArray[np.intp]]:
    """Shuffle row numbers, grouped by class when ``stratify`` is given."""
    if stratify is None:
        return [rng.permutation(n_samples)]
    labels = np.asarray(stratify)
    if labels.shape[0] != n_samples:
        raise ValueError("stratify must have one label per row")
    return [
        rng.permutation(np.flatnonzero(labels == label)) for label in np.unique(labels)
    ]


def train_test_split(
    *arrays: ArrayLike,
    test_size: float = 0.2,
    random_state: int | None = None,
    stratify: ArrayLike | None = None,
) -> list[ArrayLike]:
    """Split arrays into random training and test rows.

    Parameters
    ----------
    *arrays : array-like
        One or more arrays (or DataFrames) with the same number of rows.
    test_size : float, default=0.2
        Fraction of rows to put in the test split, between 0 and 1.
    random_state : int, optional
        Seed that makes the split reproducible.
    stratify : array-like, optional
        Class labels. When given, each class keeps the same share in both
        splits, which matters when one class is rare.

    Returns
    -------
    list
        ``[first_train, first_test, second_train, second_test, ...]``.

    Raises
    ------
    ValueError
        If no arrays are given, their lengths differ, or ``test_size`` is not
        strictly between 0 and 1.
    """
    if not arrays:
        raise ValueError("at least one array is required")
    lengths = {len(data) for data in arrays}
    if len(lengths) != 1:
        raise ValueError(f"all arrays must have the same number of rows, got {lengths}")
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    n_samples = lengths.pop()
    rng = np.random.default_rng(random_state)
    train_rows, test_rows = [], []
    for group in _shuffled_indices(n_samples, rng, stratify):
        n_test = int(round(test_size * group.size))
        test_rows.append(group[:n_test])
        train_rows.append(group[n_test:])
    train = np.sort(np.concatenate(train_rows))
    test = np.sort(np.concatenate(test_rows))
    if train.size == 0 or test.size == 0:
        raise ValueError("the split left the training or test set empty")

    result: list[ArrayLike] = []
    for data in arrays:
        result.extend([_take(data, train), _take(data, test)])
    return result


def k_fold_indices(
    n_samples: int,
    n_splits: int = 5,
    random_state: int | None = None,
    stratify: ArrayLike | None = None,
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Return training and validation row numbers for k-fold cross-validation.

    Each row lands in exactly one validation fold. Training on the other
    ``k - 1`` folds and scoring on the held-out fold, ``k`` times, shows how much
    a result varies from one split to the next.

    Parameters
    ----------
    n_samples : int
        Number of rows.
    n_splits : int, default=5
        Number of folds, at least 2.
    random_state : int, optional
        Seed for the shuffle.
    stratify : array-like, optional
        Class labels; keeps each class's share the same in every fold.

    Returns
    -------
    list of (train_rows, validation_rows)
        One pair of sorted index arrays per fold.
    """
    n_samples = check_positive_int(n_samples, "n_samples")
    n_splits = check_positive_int(n_splits, "n_splits", minimum=2)
    if n_splits > n_samples:
        raise ValueError("n_splits cannot be larger than the number of rows")

    rng = np.random.default_rng(random_state)
    fold_of_row = np.empty(n_samples, dtype=int)
    for group in _shuffled_indices(n_samples, rng, stratify):
        # Deal the shuffled rows out like cards so the folds stay balanced.
        fold_of_row[group] = np.arange(group.size) % n_splits

    folds = []
    for fold in range(n_splits):
        validation = np.flatnonzero(fold_of_row == fold)
        train = np.flatnonzero(fold_of_row != fold)
        folds.append((train, validation))
    return folds
