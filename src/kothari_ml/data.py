"""Load the credit card default dataset used by every notebook.

See ``data/README.md`` for the source, license and full data dictionary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

# The CSV lives in the repository's data folder, two levels above this package.
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "Credit_Card_Default.csv"

TARGET = "default"
DEMOGRAPHIC_COLUMNS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
STATUS_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{month}" for month in range(1, 7)]
PAYMENT_COLUMNS = [f"PAY_AMT{month}" for month in range(1, 7)]
MONEY_COLUMNS = ["LIMIT_BAL"] + BILL_COLUMNS + PAYMENT_COLUMNS
PROTECTED_COLUMNS = ["SEX", "MARRIAGE", "AGE"]
FEATURE_COLUMNS = (
    ["LIMIT_BAL"]
    + DEMOGRAPHIC_COLUMNS
    + STATUS_COLUMNS
    + BILL_COLUMNS
    + PAYMENT_COLUMNS
)


def load_credit_default(path: str | Path | None = None) -> pd.DataFrame:
    """Load the credit card default data as a DataFrame.

    The only change from the CSV is the target's name: the original
    ``default payment next month`` becomes ``default``. ``ID`` becomes the index,
    since it is a row number and not a feature.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Location of the CSV. Defaults to ``data/Credit_Card_Default.csv`` in
        this repository.

    Returns
    -------
    pandas.DataFrame
        One row per cardholder, with the 23 columns in ``FEATURE_COLUMNS`` and
        the 0/1 target column ``default``.

    Raises
    ------
    FileNotFoundError
        If the CSV is not at ``path``.
    ValueError
        If expected columns are missing.
    """
    csv_path = Path(path) if path is not None else DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"could not find the dataset at {csv_path}. "
            "See data/README.md for download instructions."
        )
    # Excel saved the file with a byte-order mark, which utf-8-sig removes.
    frame = pd.read_csv(csv_path, encoding="utf-8-sig", index_col="ID")
    frame = frame.rename(columns={"default payment next month": TARGET})

    missing = [column for column in FEATURE_COLUMNS + [TARGET] if column not in frame]
    if missing:
        raise ValueError(f"the dataset is missing these columns: {missing}")
    return frame[FEATURE_COLUMNS + [TARGET]]


def signed_log(values: ArrayLike) -> NDArray[np.float64]:
    """Compress large money amounts while keeping their sign.

    ``signed_log(x) = sign(x) * log(1 + |x|)``. A bill of NT$1,000,000 becomes
    about 13.8 and a bill of NT$1,000 about 6.9, so a handful of huge accounts
    no longer dominate distances and gradients. Negative bills (credit
    balances) stay negative, and 0 stays 0.
    """
    array = np.asarray(values, dtype=float)
    return np.sign(array) * np.log1p(np.abs(array))


def clean_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge the category codes that the data dictionary does not define.

    ``EDUCATION`` codes 0, 5 and 6 become 4 ("other"), and ``MARRIAGE`` code 0
    becomes 3 ("other"). See the data-quality notes in ``data/README.md``.
    """
    cleaned = frame.copy()
    cleaned["EDUCATION"] = cleaned["EDUCATION"].where(
        cleaned["EDUCATION"].isin([1, 2, 3, 4]), 4
    )
    cleaned["MARRIAGE"] = cleaned["MARRIAGE"].where(
        cleaned["MARRIAGE"].isin([1, 2, 3]), 3
    )
    return cleaned


def prepare_features(
    frame: pd.DataFrame, *, include_protected: bool = False, log_money: bool = True
) -> pd.DataFrame:
    """Turn the raw columns into numeric model inputs, the same way everywhere.

    1. Merge undocumented category codes (``clean_categories``).
    2. One-hot encode education, because its codes are labels and not amounts:
       ``EDU_graduate``, ``EDU_university`` and ``EDU_high_school``, with
       "other" as the baseline.
    3. Optionally compress the money columns with ``signed_log``.
    4. Leave sex, marital status and age out unless ``include_protected`` is
       set. The project uses them to audit models, not to score people.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of ``load_credit_default`` (the target column is ignored).
    include_protected : bool, default=False
        Add ``SEX_female``, ``MARRIED`` and ``AGE`` as inputs.
    log_money : bool, default=True
        Apply ``signed_log`` to every money column.

    Returns
    -------
    pandas.DataFrame
        One numeric column per model input, indexed like ``frame``.
    """
    cleaned = clean_categories(frame)
    features = pd.DataFrame(index=frame.index)
    for column in ["LIMIT_BAL", *STATUS_COLUMNS, *BILL_COLUMNS, *PAYMENT_COLUMNS]:
        values = cleaned[column].astype(float)
        features[column] = (
            signed_log(values) if log_money and column in MONEY_COLUMNS else values
        )
    for code, name in [(1, "graduate"), (2, "university"), (3, "high_school")]:
        features[f"EDU_{name}"] = (cleaned["EDUCATION"] == code).astype(float)
    if include_protected:
        features["SEX_female"] = (cleaned["SEX"] == 2).astype(float)
        features["MARRIED"] = (cleaned["MARRIAGE"] == 1).astype(float)
        features["AGE"] = cleaned["AGE"].astype(float)
    return features
