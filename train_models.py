"""Part 3 - Train and compare the 4 models, study the hyperparameters, and
save the model chosen for deployment (used by the Streamlit app).

    python train_models.py            # writes results/ and models/model.pkl

Outputs (results/):
    metrics_test.csv / .md     Accuracy, precision, recall... on the 20 % test set
    confusion_matrices.png     one confusion matrix per model (test set)
    metrics_cv.csv             repeated 5-fold CV: mean +- std (robustness)
    stability.csv              prediction changes over 30 training subsamples
    hyperparams.csv / .png     accuracy vs n_estimators and max_depth (forests)
    feature_importance.csv/.png
    threshold.csv              recall/precision vs alert threshold (deployed model)
    arbre_max_minority.txt     the scratch tree, readable
"""
import argparse
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # no window: only save PNG files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     train_test_split)
from sklearn.tree import DecisionTreeClassifier

from scratch_models import MaxMinorityForest, MaxMinorityTree

FEATURES = ["pct_rouille", "rugosite", "densite_pustules"]
TARGET = "label_malade"
SEED = 42

# Reference palette: one fixed color per model, same in every figure
MODEL_COLORS = {
    "Arbre Max-Minority (scratch)": "#257de0",
    "Forêt Max-Minority (scratch)": "#f47230",
    "Arbre scikit-learn (Gini)": "#00b894",
    "Forêt scikit-learn (Gini)": "#f2a600",
}
PERMUTATION_COLOR = "#6a4ce2"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def make_models(depth_tree, depth_forest):
    """The 4 configurations compared in the subject (key -> (label, model))."""
    return {
        "tree_mm": ("Arbre Max-Minority (scratch)",
                    MaxMinorityTree(max_depth=depth_tree)),
        "forest_mm": ("Forêt Max-Minority (scratch)",
                      MaxMinorityForest(n_estimators=100, max_depth=depth_forest,
                                        random_state=SEED)),
        "tree_sk": ("Arbre scikit-learn (Gini)",
                    DecisionTreeClassifier(criterion="gini", random_state=SEED)),
        "forest_sk": ("Forêt scikit-learn (Gini)",
                      RandomForestClassifier(n_estimators=100, criterion="gini",
                                             random_state=SEED)),
    }


def copy_model(model):
    """Fresh, unfitted copy (sklearn clone does not know the scratch classes)."""
    if isinstance(model, (MaxMinorityTree, MaxMinorityForest)):
        return type(model)(**{k: v for k, v in vars(model).items()
                              if not k.endswith("_")})
    return clone(model)


def scores(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "FN": int(fn), "FP": int(fp), "TN": int(tn), "TP": int(tp),
    }


def cv_accuracy(model, X, y, n_splits=5):
    """Mean accuracy of a model with stratified k-fold CV (training set only)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    accs = [accuracy_score(y[te], copy_model(model).fit(X[tr], y[tr]).predict(X[te]))
            for tr, te in cv.split(X, y)]
    return float(np.mean(accs))


# --------------------------------------------------------------------------
# Hyperparameter study (cross-validation on the TRAINING set only)
# --------------------------------------------------------------------------
DEPTHS = [1, 2, 3, 4, 6, 8, 12]
N_TREES = [1, 5, 10, 25, 50, 100, 200]


def hyperparameter_study(X, y):
    rows = []
    for d in DEPTHS:
        rows.append(("max_depth", d, "Arbre Max-Minority (scratch)",
                     cv_accuracy(MaxMinorityTree(max_depth=d), X, y)))
        rows.append(("max_depth", d, "Forêt Max-Minority (scratch)",
                     cv_accuracy(MaxMinorityForest(50, max_depth=d,
                                                   random_state=SEED), X, y)))
        rows.append(("max_depth", d, "Forêt scikit-learn (Gini)",
                     cv_accuracy(RandomForestClassifier(50, max_depth=d,
                                                        random_state=SEED), X, y)))
    for n in N_TREES:
        rows.append(("n_estimators", n, "Forêt Max-Minority (scratch)",
                     cv_accuracy(MaxMinorityForest(n, max_depth=6,
                                                   random_state=SEED), X, y)))
        rows.append(("n_estimators", n, "Forêt scikit-learn (Gini)",
                     cv_accuracy(RandomForestClassifier(n, random_state=SEED), X, y)))
    return pd.DataFrame(rows, columns=["parameter", "value", "model", "cv_accuracy"])


def stability_study(models, X_tr, y_tr, X_te, y_te, n_runs=30, frac=0.7):
    """Train each model on n_runs random subsamples; report the spread of test
    accuracy and the share of test leaves whose prediction is not unanimous."""
    rng = np.random.default_rng(SEED)
    subsets = [rng.choice(len(y_tr), int(frac * len(y_tr)), replace=False)
               for _ in range(n_runs)]
    rows = {}
    for key, (label, model) in models.items():
        preds = np.array([copy_model(model).fit(X_tr[i], y_tr[i]).predict(X_te)
                          for i in subsets])            # (n_runs, n_test)
        accs = (preds == y_te).mean(axis=1)
        p = preds.mean(axis=0)                          # vote share per leaf
        rows[label] = {"acc_mean": accs.mean(), "acc_std": accs.std(),
                       "acc_min": accs.min(),
                       "unstable_leaves": int(((p > 0) & (p < 1)).sum()),
                       "pred_variance": float((p * (1 - p)).mean())}
    return pd.DataFrame(rows).T.rename_axis("model")


def threshold_study(model, X, y, thresholds=(0.5, 0.4, 0.3, 0.2, 0.1)):
    """Recall / precision of a model when the alert threshold on P(malade) is
    lowered (repeated CV on the training set, all folds pooled)."""
    probas, truth = [], []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    for tr, te in cv.split(X, y):
        probas.append(copy_model(model).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
        truth.append(y[te])
    p, t = np.concatenate(probas), np.concatenate(truth)
    rows = []
    for th in thresholds:
        pred = (p >= th).astype(int)
        s = scores(t, pred)
        rows.append({"threshold": th, "recall": s["recall"],
                     "precision": s["precision"], "FN": s["FN"], "FP": s["FP"]})
    return pd.DataFrame(rows)


def best_depth(hp, model_label):
    """Smallest depth reaching the best CV accuracy (simpler model on ties)."""
    sub = hp[(hp.parameter == "max_depth") & (hp.model == model_label)]
    best = sub.cv_accuracy.max()
    return int(sub[sub.cv_accuracy >= best - 1e-12].value.min())


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_confusions(results, path):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (label, r) in zip(axes, results.items()):
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() / 2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.sum() / 4 else TEXT)
        ax.set_xticks([0, 1], ["prédit saine", "prédit malade"], fontsize=9)
        ax.set_yticks([0, 1], ["vraie saine", "vraie malade"], fontsize=9)
        ax.set_title(f"{label}\nFN={r['FN']}  FP={r['FP']}", fontsize=10, color=TEXT)
    fig.suptitle("Matrices de confusion - jeu de test (20 %)", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_hyperparams(hp, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    labels = ["Arbre Max-Minority (scratch)", "Forêt Max-Minority (scratch)",
              "Forêt scikit-learn (Gini)"]
    for ax, param, title in [(axes[0], "max_depth", "Profondeur maximale"),
                             (axes[1], "n_estimators", "Nombre d'arbres")]:
        for label in labels:
            color = MODEL_COLORS[label]
            sub = hp[(hp.parameter == param) & (hp.model == label)]
            if sub.empty:
                continue
            ax.plot(sub.value, sub.cv_accuracy, color=color, linewidth=2,
                    marker="o", markersize=5, label=label)
        if param == "n_estimators":
            ax.set_xscale("log")
        ax.set_xlabel(title, color=TEXT_2)
        ax.set_ylabel("Accuracy (CV 5-fold, train)", color=TEXT_2)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importances(imp, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(imp.index))
    width = 0.26
    colors = [MODEL_COLORS["Forêt Max-Minority (scratch)"],
              MODEL_COLORS["Forêt scikit-learn (Gini)"], PERMUTATION_COLOR]
    for k, (col, color) in enumerate(zip(imp.columns, colors)):
        bars = ax.bar(x + (k - 1) * width, imp[col], width * 0.92, color=color,
                      label=col)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, color=TEXT_2, padding=2)
    ax.set_xticks(x, imp.index)
    ax.set_ylabel("Importance (normalisée)", color=TEXT_2)
    ax.set_title("Importance des variables", color=TEXT)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="features.csv")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--model-out", default="models/model.pkl")
    parser.add_argument("--deploy", default=None,
                        choices=["tree_mm", "forest_mm", "tree_sk", "forest_sk"],
                        help="Force the deployed model (default: best CV recall)")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    df = pd.read_csv(args.csv)
    X, y = df[FEATURES].to_numpy(float), df[TARGET].to_numpy(int)

    # 80 % train / 20 % test, stratified so both sets keep the 50/50 balance
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    print(f"Train: {len(y_tr)}  Test: {len(y_te)}\n")

    # 1) Hyperparameters, chosen by CV on the training set (no test leakage)
    t0 = time.time()
    hp = hyperparameter_study(X_tr, y_tr)
    hp.to_csv(out / "hyperparams.csv", index=False)
    plot_hyperparams(hp, out / "hyperparams.png")
    d_tree = best_depth(hp, "Arbre Max-Minority (scratch)")
    d_forest = best_depth(hp, "Forêt Max-Minority (scratch)")
    print(f"Hyperparameter study ({time.time() - t0:.0f}s): "
          f"max_depth tree={d_tree}, forest={d_forest}\n")

    # 2) Train the 4 models and evaluate them on the test set
    models = make_models(d_tree, d_forest)
    results, fitted = {}, {}
    for key, (label, model) in models.items():
        fitted[key] = model.fit(X_tr, y_tr)
        results[label] = scores(y_te, model.predict(X_te))
    test = pd.DataFrame(results).T
    test = test.astype({c: int for c in ("FN", "FP", "TN", "TP")})
    test.index.name = "model"
    test.to_csv(out / "metrics_test.csv")
    rates = ["accuracy", "precision", "recall", "f1"]
    (out / "metrics_test.md").write_text(       # rates with 4 decimals, counts as int
        test.astype(object).assign(**{c: test[c].map("{:.4f}".format) for c in rates})
        .to_markdown(), encoding="utf-8")
    plot_confusions(results, out / "confusion_matrices.png")
    print("Test set (20 %):")
    print(test.to_string(float_format=lambda v: f"{v:.4f}"), "\n")

    # 3) Robustness: repeated stratified 5-fold CV on the whole dataset
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    cv_rows = []
    for key, (label, model) in models.items():
        s = [scores(y[te], copy_model(model).fit(X[tr], y[tr]).predict(X[te]))
             for tr, te in cv.split(X, y)]
        s = pd.DataFrame(s)
        cv_rows.append({"model": label, "key": key,
                        **{f"{m}_mean": s[m].mean() for m in
                           ("accuracy", "precision", "recall", "f1")},
                        **{f"{m}_std": s[m].std() for m in ("accuracy", "recall")},
                        "FN_total": int(s.FN.sum()), "FP_total": int(s.FP.sum())})
    cvdf = pd.DataFrame(cv_rows).set_index("model")
    cvdf.to_csv(out / "metrics_cv.csv")
    print("Repeated 5-fold CV (5 x 5 = 25 folds, whole dataset):")
    print(cvdf.drop(columns="key").to_string(float_format=lambda v: f"{v:.4f}"), "\n")

    # 3b) Stability: retrain on 30 random subsamples of the training set and
    #     measure how often the test predictions change (variance of a model)
    stab = stability_study(models, X_tr, y_tr, X_te, y_te)
    stab.to_csv(out / "stability.csv")
    print("Stability (30 subsamples of 70 % of the training set):")
    print(stab.to_string(float_format=lambda v: f"{v:.4f}"), "\n")

    # 4) Feature importance
    perm = permutation_importance(fitted["forest_sk"], X_te, y_te, n_repeats=30,
                                  random_state=SEED, scoring="recall")
    perm_imp = np.clip(perm.importances_mean, 0, None)
    imp = pd.DataFrame({
        "Forêt Max-Minority (gain de pureté)": fitted["forest_mm"].feature_importances_,
        "Forêt scikit-learn (Gini MDI)": fitted["forest_sk"].feature_importances_,
        "Permutation (recall, forêt sklearn)":
            perm_imp / perm_imp.sum() if perm_imp.sum() else perm_imp,
    }, index=FEATURES)
    imp.to_csv(out / "feature_importance.csv")
    plot_importances(imp, out / "feature_importance.png")
    print("Feature importance:")
    print(imp.round(3).to_string(), "\n")

    (out / "arbre_max_minority.txt").write_text(
        fitted["tree_mm"].to_text(FEATURES), encoding="utf-8")

    # 5) Deployed model: best mean CV recall (missing a sick leaf is the
    #    costliest error), then best F1, then the simplest model on ties
    order = ["tree_mm", "tree_sk", "forest_mm", "forest_sk"]   # simplest first
    ranked = cvdf.assign(rank=cvdf.key.map(order.index)).sort_values(
        ["recall_mean", "f1_mean", "rank"], ascending=[False, False, True])
    key = args.deploy or ranked.key.iloc[0]
    label = models[key][0]
    bundle = {"model": fitted[key], "name": label, "features": FEATURES,
              "test_metrics": results[label]}
    Path(args.model_out).parent.mkdir(exist_ok=True)
    with open(args.model_out, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Deployed model: {label} -> {args.model_out}\n")

    # 6) Alert threshold of the deployed model: fewer FN costs more FP
    th = threshold_study(models[key][1], X_tr, y_tr)
    th.to_csv(out / "threshold.csv", index=False)
    print("Alert threshold on P(malade), deployed model (CV on train):")
    print(th.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
