"""Tests for the credit card data loader."""

import numpy as np
import pandas as pd
import pytest

from kothari_ml.data import (
    FEATURE_COLUMNS,
    TARGET,
    clean_categories,
    load_credit_default,
    prepare_features,
    signed_log,
)


def test_loads_every_cardholder_with_expected_columns():
    frame = load_credit_default()
    assert frame.shape == (30_000, 24)
    assert list(frame.columns) == FEATURE_COLUMNS + [TARGET]
    assert frame.index.name == "ID"


def test_target_is_binary_with_documented_default_rate():
    target = load_credit_default()[TARGET]
    assert set(target.unique()) == {0, 1}
    # data/README.md documents 6,636 defaults
    assert target.sum() == 6_636


def test_has_no_missing_values():
    assert not load_credit_default().isna().any().any()


def test_missing_file_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_credit_default(tmp_path / "nope.csv")


def test_missing_column_is_reported(tmp_path):
    path = tmp_path / "broken.csv"
    pd.DataFrame({"ID": [1], "LIMIT_BAL": [1000]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing these columns"):
        load_credit_default(path)


def test_signed_log_by_hand():
    np.testing.assert_allclose(
        signed_log([0.0, np.e - 1, -(np.e - 1)]), [0.0, 1.0, -1.0]
    )


def test_clean_categories_merges_undocumented_codes():
    frame = pd.DataFrame({"EDUCATION": [0, 1, 5, 6, 4], "MARRIAGE": [0, 1, 2, 3, 0]})
    cleaned = clean_categories(frame)
    assert cleaned["EDUCATION"].tolist() == [4, 1, 4, 4, 4]
    assert cleaned["MARRIAGE"].tolist() == [3, 1, 2, 3, 3]
    assert frame["EDUCATION"].tolist() == [0, 1, 5, 6, 4]  # input untouched


def test_prepare_features_leaves_out_protected_columns_by_default():
    frame = load_credit_default()
    features = prepare_features(frame)
    assert not {"SEX", "SEX_female", "MARRIAGE", "MARRIED", "AGE"} & set(features)
    # limit + 6 statuses + 6 bills + 6 payments + 3 education columns
    assert features.shape == (30_000, 22)
    assert not features.isna().any().any()
    with_protected = prepare_features(frame, include_protected=True)
    assert {"SEX_female", "MARRIED", "AGE"} <= set(with_protected)


def test_prepare_features_one_hot_and_log():
    frame = load_credit_default().head(200)
    features = prepare_features(frame)
    education = features[["EDU_graduate", "EDU_university", "EDU_high_school"]]
    assert education.sum(axis=1).max() == 1.0
    np.testing.assert_allclose(features["LIMIT_BAL"], np.log1p(frame["LIMIT_BAL"]))
    raw = prepare_features(frame, log_money=False)
    np.testing.assert_allclose(raw["BILL_AMT1"], frame["BILL_AMT1"])
