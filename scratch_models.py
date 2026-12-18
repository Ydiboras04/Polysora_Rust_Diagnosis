"""Part 3.1 - Max-Minority decision tree and random forest "from scratch".

Both models expose a scikit-learn-like API (fit / predict / predict_proba /
feature_importances_) so they can be compared and pickled the same way.
"""
from dataclasses import dataclass

import numpy as np

from max_minority import purete, trouver_meilleur_split

# Two P_split values closer than this are considered equal (float rounding)
EPS = 1e-9


@dataclass
class Node:
    """Tree node. A leaf has feature=None and only stores its prediction."""
    prediction: int                 # majority class of the node
    proba: float                    # share of class 1 in the node
    n_samples: int
    feature: int = None             # index of the split feature
    seuil: float = None             # go left if x[feature] <= seuil
    left: "Node" = None
    right: "Node" = None

    @property
    def is_leaf(self):
        return self.feature is None


def build_tree(X, y, depth=0, max_depth=5, min_samples_split=2,
               max_features=None, rng=None, importances=None):
    """Recursively build a Max-Minority tree and return its root Node.

    Stops when the node is pure (P(t) = 1), max_depth is reached, the node is
    too small, or no threshold exists (constant features).
    A split with zero purity gain is still made, as the subject requires:
    Max-Minority often has zero-gain plateaus that a deeper split can resolve.
    max_features: number of features drawn at random at each node (None = all).
    importances: optional array accumulating the purity gain of each feature.
    """
    n = len(y)
    p1 = float(np.mean(y)) if n else 0.0
    node = Node(prediction=int(p1 > 0.5), proba=p1, n_samples=n)

    p_parent = purete(y)
    if p_parent == 1.0 or depth >= max_depth or n < min_samples_split:
        return node

    # Features examined at this node (random subset for the forest)
    n_feat = X.shape[1]
    features = np.arange(n_feat)
    if max_features is not None and max_features < n_feat:
        rng = rng if rng is not None else np.random.default_rng()
        features = rng.choice(n_feat, size=max_features, replace=False)

    # Keep the feature/threshold with the highest weighted purity
    # (EPS: a float-rounding difference is a tie, the first feature wins)
    best_f, best_s, best_p = None, None, -1.0
    for f in features:
        s, p = trouver_meilleur_split(X[:, f], y)
        if s is not None and p > best_p + EPS:
            best_f, best_s, best_p = f, s, p

    if best_f is None:              # every candidate feature is constant
        return node

    if importances is not None:     # weighted purity gain, used for importance
        importances[best_f] += n * max(best_p - p_parent, 0.0)

    mask = X[:, best_f] <= best_s
    node.feature, node.seuil = int(best_f), float(best_s)
    kwargs = dict(max_depth=max_depth, min_samples_split=min_samples_split,
                  max_features=max_features, rng=rng, importances=importances)
    node.left = build_tree(X[mask], y[mask], depth + 1, **kwargs)
    node.right = build_tree(X[~mask], y[~mask], depth + 1, **kwargs)
    return node


def predict_one(node, x):
    """Follow the splits down to a leaf for a single sample."""
    while not node.is_leaf:
        node = node.left if x[node.feature] <= node.seuil else node.right
    return node


class MaxMinorityTree:
    """Decision tree using the Max-Minority purity criterion."""

    def __init__(self, max_depth=5, min_samples_split=2, max_features=None,
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        imp = np.zeros(self.n_features_in_)
        self.root_ = build_tree(X, y, 0, self.max_depth, self.min_samples_split,
                                self.max_features, rng, imp)
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p1 = np.array([predict_one(self.root_, x).proba for x in X])
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([predict_one(self.root_, x).prediction for x in X])

    def depth(self, node=None):
        node = node or self.root_
        if node.is_leaf:
            return 0
        return 1 + max(self.depth(node.left), self.depth(node.right))

    def n_leaves(self, node=None):
        node = node or self.root_
        if node.is_leaf:
            return 1
        return self.n_leaves(node.left) + self.n_leaves(node.right)

    def to_text(self, feature_names=None, node=None, indent=""):
        """Readable representation of the tree (like sklearn export_text)."""
        node = node or self.root_
        names = feature_names or [f"x{i}" for i in range(self.n_features_in_)]
        if node.is_leaf:
            label = "malade" if node.prediction else "saine"
            return f"{indent}-> {label} (n={node.n_samples}, p1={node.proba:.2f})\n"
        name = names[node.feature]
        return (f"{indent}{name} <= {node.seuil:.4g}\n"
                + self.to_text(names, node.left, indent + "|   ")
                + f"{indent}{name} >  {node.seuil:.4g}\n"
                + self.to_text(names, node.right, indent + "|   "))


class MaxMinorityForest:
    """Simplified random forest of Max-Minority trees.

    - Bagging: each tree is trained on N rows drawn WITH replacement
      (np.random.choice).
    - Random feature subset at each node (max_features, "sqrt" like sklearn).
    - Final prediction: majority vote of the trees.
    """

    def __init__(self, n_estimators=100, max_depth=5, min_samples_split=2,
                 max_features="sqrt", random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    def _n_features_per_node(self, n_feat):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_feat)))
        return self.max_features               # int or None (= all features)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        n, n_feat = X.shape
        self.n_features_in_ = n_feat
        np.random.seed(self.random_state)      # reproducible bagging
        k = self._n_features_per_node(n_feat)

        self.trees_ = []
        for i in range(self.n_estimators):
            idx = np.random.choice(n, size=n, replace=True)   # bootstrap sample
            seed = None if self.random_state is None else self.random_state + i
            tree = MaxMinorityTree(self.max_depth, self.min_samples_split, k, seed)
            self.trees_.append(tree.fit(X[idx], y[idx]))

        imp = np.mean([t.feature_importances_ for t in self.trees_], axis=0)
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def _votes(self, X):
        """Matrix (n_trees, n_samples) of each tree's predicted class."""
        X = np.asarray(X, dtype=float)
        return np.array([t.predict(X) for t in self.trees_])

    def predict_proba(self, X):
        p1 = self._votes(X).mean(axis=0)       # share of trees voting "malade"
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        # Majority vote (ties -> "malade": safer for the farmer)
        return (self._votes(X).mean(axis=0) >= 0.5).astype(int)
