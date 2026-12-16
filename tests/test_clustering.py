"""Tests for KMeans and DBSCAN."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import adjusted_rand_score

from kothari_ml._validation import NotFittedError
from kothari_ml.clustering import DBSCAN, NOISE, KMeans

RNG = np.random.default_rng(0)
CENTERS = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
BLOBS = np.vstack([center + RNG.normal(0, 0.6, (60, 2)) for center in CENTERS])
TRUE_GROUPS = np.repeat([0, 1, 2], 60)
OUTLIERS = np.array([[20.0, 20.0], [-15.0, 10.0]])


def test_kmeans_two_obvious_groups_by_hand():
    points = np.array([[0.0], [1.0], [10.0], [11.0]])
    model = KMeans(n_clusters=2, random_state=0).fit(points)
    np.testing.assert_allclose(np.sort(model.cluster_centers_[:, 0]), [0.5, 10.5])
    # Each point is 0.5 from its center: inertia = 4 * 0.25.
    assert model.inertia_ == pytest.approx(1.0)


def test_kmeans_finds_the_blobs_and_matches_scikit_learn():
    ours = KMeans(n_clusters=3, random_state=0).fit(BLOBS)
    theirs = SklearnKMeans(n_clusters=3, n_init=10, random_state=0).fit(BLOBS)
    assert adjusted_rand_score(TRUE_GROUPS, ours.labels_) == 1.0
    assert ours.inertia_ == pytest.approx(theirs.inertia_)


def test_kmeans_predict_matches_training_labels():
    model = KMeans(n_clusters=3, random_state=0).fit(BLOBS)
    np.testing.assert_array_equal(model.predict(BLOBS), model.labels_)


def test_kmeans_more_clusters_never_raise_best_inertia():
    inertias = [
        KMeans(n_clusters=k, random_state=0).fit(BLOBS).inertia_ for k in range(1, 6)
    ]
    assert all(
        later <= earlier for earlier, later in zip(inertias, inertias[1:], strict=False)
    )


def test_kmeans_is_reproducible():
    first = KMeans(n_clusters=3, n_init=1, random_state=5).fit(BLOBS)
    second = KMeans(n_clusters=3, n_init=1, random_state=5).fit(BLOBS)
    np.testing.assert_allclose(first.cluster_centers_, second.cluster_centers_)


def test_kmeans_rejects_more_clusters_than_rows():
    with pytest.raises(ValueError, match="cannot exceed"):
        KMeans(n_clusters=5).fit(np.ones((3, 2)))


def test_kmeans_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        KMeans().predict(BLOBS)


def test_dbscan_hand_computed_example():
    # Two tight groups of three and one far point. With eps=1.5 and
    # min_samples=3, each group's points are core points; the far point is noise.
    points = np.array(
        [[0, 0], [1, 0], [0, 1], [10, 10], [11, 10], [10, 11], [50, 50]], float
    )
    model = DBSCAN(eps=1.5, min_samples=3).fit(points)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, NOISE])
    assert model.n_clusters_ == 2


def test_dbscan_border_point_joins_but_does_not_extend():
    # With eps=1 and min_samples=4, the four points near 0 are core points.
    # The point at 1.5 has only 3 neighbors, so it joins as a border point
    # (it is within eps of 0.6) but does not spread the cluster. The point at
    # 2.4 is only near that border point, so it stays noise.
    points = np.array([[0.0], [0.2], [0.4], [0.6], [1.5], [2.4]])
    model = DBSCAN(eps=1.0, min_samples=4).fit(points)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, 0, NOISE])
    np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2, 3])


def test_dbscan_matches_scikit_learn_and_flags_outliers():
    data = np.vstack([BLOBS, OUTLIERS])
    ours = DBSCAN(eps=0.8, min_samples=5).fit(data)
    theirs = SklearnDBSCAN(eps=0.8, min_samples=5).fit(data)
    assert adjusted_rand_score(theirs.labels_, ours.labels_) == 1.0
    np.testing.assert_array_equal(
        ours.core_sample_indices_, theirs.core_sample_indices_
    )
    assert (ours.labels_[-2:] == NOISE).all()


def test_dbscan_tiny_eps_makes_everything_noise():
    model = DBSCAN(eps=1e-3, min_samples=2).fit(BLOBS)
    assert (model.labels_ == NOISE).all() and model.n_clusters_ == 0


@pytest.mark.parametrize(
    ("settings", "message"), [({"eps": 0}, "eps"), ({"min_samples": 0}, "min_samples")]
)
def test_dbscan_invalid_settings_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        DBSCAN(**settings)
