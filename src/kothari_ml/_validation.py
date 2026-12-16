"""Input checks shared by every model in the package.

Each model calls these helpers at its boundary (``fit``, ``predict`` and
``transform``), so bad inputs fail early with a message that names the problem.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class NotFittedError(RuntimeError):
    """Raised when a model is used before ``fit`` has been called."""


def check_features(features: ArrayLike, name: str = "features") -> NDArray[np.float64]:
    """Convert features to a finite, nonempty two-dimensional float array.

    Parameters
    ----------
    features : array-like of shape (n_samples, n_features)
        Observations in rows and features in columns. A pandas DataFrame works.
    name : str, default="features"
        Name used in error messages.

    Returns
    -------
    numpy.ndarray of shape (n_samples, n_features)
        A float copy or view of the input.

    Raises
    ------
    ValueError
        If the input is not two-dimensional, is empty, or contains NaN or
        infinite values.
    """
    try:
        array = np.asarray(features, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain only numbers") from error
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D array of shape (n_samples, n_features), "
            f"but it has {array.ndim} dimension(s)"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must have at least one row and one column")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must not contain NaN or infinite values")
    return array


def check_targets(targets: ArrayLike, n_samples: int) -> NDArray[np.float64]:
    """Convert targets to a finite one-dimensional float array.

    Parameters
    ----------
    targets : array-like of shape (n_samples,)
        One target value per observation.
    n_samples : int
        Number of rows in the matching feature array.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        The targets as floats.

    Raises
    ------
    ValueError
        If the targets are not one-dimensional, do not match the number of
        rows, or contain NaN or infinite values.
    """
    try:
        array = np.asarray(targets, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("targets must contain only numbers") from error
    if array.ndim != 1:
        raise ValueError(
            f"targets must be a 1D array, but it has {array.ndim} dimension(s)"
        )
    if array.shape[0] != n_samples:
        raise ValueError(
            f"features have {n_samples} rows but targets have {array.shape[0]} "
            "values; they must match"
        )
    if not np.isfinite(array).all():
        raise ValueError("targets must not contain NaN or infinite values")
    return array


def check_binary_targets(targets: ArrayLike, n_samples: int) -> NDArray[np.float64]:
    """Check that targets are the binary labels 0 and 1.

    Parameters
    ----------
    targets : array-like of shape (n_samples,)
        Labels, each 0 or 1.
    n_samples : int
        Number of rows in the matching feature array.

    Returns
    -------
    numpy.ndarray of shape (n_samples,)
        The labels as floats.

    Raises
    ------
    ValueError
        If any label is not 0 or 1, or both classes are not present.
    """
    array = check_targets(targets, n_samples)
    labels = np.unique(array)
    if not np.isin(labels, [0.0, 1.0]).all():
        raise ValueError(f"targets must be 0 or 1, but found {labels.tolist()}")
    if labels.size < 2:
        raise ValueError("targets must contain both classes, 0 and 1")
    return array


def check_n_features(features: NDArray[np.float64], expected: int) -> None:
    """Check that new data has the same number of features as the training data.

    Raises
    ------
    ValueError
        If the column counts differ.
    """
    if features.shape[1] != expected:
        raise ValueError(
            f"the model was fit with {expected} features, but this input has "
            f"{features.shape[1]}"
        )


def check_is_fitted(model: object, attribute: str) -> None:
    """Raise ``NotFittedError`` if ``model`` has not been fit yet.

    Parameters
    ----------
    model : object
        Any model from this package.
    attribute : str
        A fitted attribute (ending in an underscore) that ``fit`` creates.
    """
    if not hasattr(model, attribute):
        raise NotFittedError(
            f"{type(model).__name__} is not fitted yet. Call fit before using it."
        )


def check_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Check that a setting is an integer of at least ``minimum``.

    Raises
    ------
    ValueError
        If the value is not an integer or is below ``minimum``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def check_positive_float(value: float, name: str, allow_zero: bool = False) -> float:
    """Check that a setting is a positive (or nonnegative) finite number.

    Raises
    ------
    ValueError
        If the value is not a finite number in the allowed range.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value}")
    if number < 0 or (number == 0 and not allow_zero):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}, got {value}")
    return number


def check_class_weight(class_weight: str | None) -> str | None:
    """Check the ``class_weight`` setting used by the binary classifiers.

    Raises
    ------
    ValueError
        If the value is not ``None`` or ``"balanced"``.
    """
    if class_weight not in (None, "balanced"):
        raise ValueError(
            f"class_weight must be None or 'balanced', got {class_weight!r}"
        )
    return class_weight


def sample_weights(targets: NDArray[np.float64], class_weight: str | None) -> NDArray:
    """Return one weight per observation for a binary classifier.

    With ``"balanced"``, each class gets total weight ``n_samples / 2``, so a
    rare class (like defaults) counts as much as a common one during training.
    """
    if class_weight is None:
        return np.ones_like(targets)
    n_samples = targets.shape[0]
    n_positive = targets.sum()
    n_negative = n_samples - n_positive
    return np.where(
        targets == 1.0,
        n_samples / (2.0 * n_positive),
        n_samples / (2.0 * n_negative),
    )


def pairwise_squared_distances(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return squared Euclidean distances between every row of two arrays.

    Uses ``|a - b|^2 = |a|^2 + |b|^2 - 2 a.b`` so the whole grid is computed
    with one matrix product. Tiny negative values from rounding are set to 0.

    Returns
    -------
    numpy.ndarray of shape (len(first), len(second))
    """
    squared = (
        np.sum(first**2, axis=1)[:, None]
        + np.sum(second**2, axis=1)[None, :]
        - 2.0 * first @ second.T
    )
    return np.maximum(squared, 0.0)
