"""Tests for train_test_split and k_fold_indices."""

import numpy as np
import pandas as pd
import pytest

from kothari_ml.model_selection import k_fold_indices, train_test_split


def test_split_sizes_and_no_overlap():
    rows = np.arange(100)
    train, test = train_test_split(rows, test_size=0.25, random_state=0)
    assert len(train) == 75 and len(test) == 25
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(rows)


def test_split_keeps_rows_aligned_across_arrays():
    features = np.arange(50).reshape(-1, 1)
    targets = np.arange(50) * 10
    x_train, x_test, y_train, y_test = train_test_split(
        features, targets, random_state=3
    )
    np.testing.assert_array_equal(x_train[:, 0] * 10, y_train)
    np.testing.assert_array_equal(x_test[:, 0] * 10, y_test)


def test_same_seed_gives_same_split():
    rows = np.arange(40)
    first = train_test_split(rows, random_state=7)
    second = train_test_split(rows, random_state=7)
    np.testing.assert_array_equal(first[1], second[1])


def test_stratify_preserves_class_share():
    labels = np.array([1] * 20 + [0] * 80)
    _, test_labels = train_test_split(
        labels, test_size=0.25, random_state=0, stratify=labels
    )
    assert test_labels.mean() == pytest.approx(0.2)


def test_dataframes_stay_dataframes():
    frame = pd.DataFrame({"a": range(10)})
    train, test = train_test_split(frame, random_state=0)
    assert isinstance(train, pd.DataFrame) and isinstance(test, pd.DataFrame)


@pytest.mark.parametrize("test_size", [0.0, 1.0, 1.5])
def test_invalid_test_size(test_size):
    with pytest.raises(ValueError, match="test_size"):
        train_test_split(np.arange(10), test_size=test_size)


def test_mismatched_lengths():
    with pytest.raises(ValueError, match="same number of rows"):
        train_test_split(np.arange(10), np.arange(9))


def test_k_fold_covers_every_row_once():
    folds = k_fold_indices(23, n_splits=5, random_state=0)
    validation_rows = np.concatenate([validation for _, validation in folds])
    assert sorted(validation_rows) == list(range(23))
    for train, validation in folds:
        assert set(train).isdisjoint(validation)


def test_stratified_k_fold_balances_classes():
    labels = np.array([1] * 10 + [0] * 40)
    for _, validation in k_fold_indices(
        50, n_splits=5, random_state=0, stratify=labels
    ):
        assert labels[validation].sum() == 2


def test_k_fold_rejects_too_many_splits():
    with pytest.raises(ValueError, match="n_splits"):
        k_fold_indices(3, n_splits=5)
