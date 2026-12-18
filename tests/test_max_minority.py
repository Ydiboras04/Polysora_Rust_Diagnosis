"""Tests for Part 2: checks the optimised split search against a naive version."""
import numpy as np

from max_minority import purete, trouver_meilleur_split


def naive_best_split(x, y):
    """Reference: recompute P(G) and P(D) from scratch for every threshold."""
    values = np.unique(x)
    best = (None, -1.0)
    for a, b in zip(values[:-1], values[1:]):
        s = (a + b) / 2
        g, d = y[x <= s], y[x > s]
        p = len(g) / len(y) * purete(g) + len(d) / len(y) * purete(d)
        if p > best[1]:
            best = (s, p)
    return best


def test_purete_examples_from_subject():
    assert purete([0] * 9 + [1]) == 0.9          # 90 % / 10 %  -> 0.9
    assert purete([0, 1, 0, 1]) == 0.5           # 50 / 50      -> 0.5
    assert purete([1, 1, 1]) == 1.0              # pure node
    assert purete([]) == 0.0


def test_perfect_split():
    x = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    y = np.array([0, 0, 0, 1, 1, 1])
    seuil, p = trouver_meilleur_split(x, y)
    assert seuil == 6.5 and p == 1.0


def test_constant_column_has_no_split():
    seuil, p = trouver_meilleur_split([5, 5, 5, 5], [0, 1, 1, 1])
    assert seuil is None and p == 0.75


def test_threshold_lies_between_unique_values():
    x = np.array([1, 1, 2, 2, 3, 3])
    y = np.array([0, 0, 0, 1, 1, 1])
    seuil, _ = trouver_meilleur_split(x, y)
    assert seuil in (1.5, 2.5)


def test_matches_naive_on_random_data():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(2, 60)
        x = rng.integers(0, 15, n).astype(float)     # many ties on purpose
        y = rng.integers(0, 2, n)
        if len(np.unique(x)) < 2:
            continue
        s1, p1 = trouver_meilleur_split(x, y)
        s2, p2 = naive_best_split(x, y)
        assert np.isclose(p1, p2) and np.isclose(s1, s2)
