"""Tests for Part 3.1: Max-Minority tree and forest built from scratch."""
import pickle

import numpy as np

from scratch_models import MaxMinorityForest, MaxMinorityTree, build_tree


def toy_data(n=200, seed=0):
    """Two noisy blobs: class 1 has larger values on both features."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, 2)) + 2.5 * y[:, None]
    return X, y


def test_pure_node_is_a_leaf():
    node = build_tree(np.array([[1.0], [2.0], [3.0]]), np.array([1, 1, 1]))
    assert node.is_leaf and node.prediction == 1


def test_max_depth_is_respected():
    X, y = toy_data()
    for d in (0, 1, 3):
        assert MaxMinorityTree(max_depth=d).fit(X, y).depth() <= d


def test_deep_tree_fits_training_data():
    X, y = toy_data()
    tree = MaxMinorityTree(max_depth=50).fit(X, y)
    assert (tree.predict(X) == y).mean() == 1.0      # grown until pure leaves


def test_forest_is_reproducible_and_votes():
    X, y = toy_data()
    f1 = MaxMinorityForest(n_estimators=15, max_depth=3, random_state=1).fit(X, y)
    f2 = MaxMinorityForest(n_estimators=15, max_depth=3, random_state=1).fit(X, y)
    assert len(f1.trees_) == 15
    assert np.array_equal(f1.predict(X), f2.predict(X))
    proba = f1.predict_proba(X)[:, 1]
    assert np.array_equal(f1.predict(X), (proba >= 0.5).astype(int))
    assert (f1.predict(X) == y).mean() > 0.9


def test_feature_importances_sum_to_one():
    X, y = toy_data()
    imp = MaxMinorityForest(10, max_depth=3, random_state=0).fit(X, y).feature_importances_
    assert np.isclose(imp.sum(), 1.0)


def test_models_can_be_pickled():
    X, y = toy_data()
    forest = MaxMinorityForest(5, max_depth=2, random_state=0).fit(X, y)
    clone = pickle.loads(pickle.dumps(forest))
    assert np.array_equal(clone.predict(X), forest.predict(X))
