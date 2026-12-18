# Part 3 – Trees and forests: from scratch vs scikit-learn

All numbers below come from `python train_models.py` (log in
[`results/train_log.txt`](results/train_log.txt)). The data is `features.csv`:
800 leaves (400 healthy, 400 diseased), 3 features (`pct_rouille`, `rugosite`,
`densite_pustules`). It is split 80 % / 20 % (640 / 160), stratified, with seed 42.

## Setup

| # | Model | Settings |
|---|---|---|
| 1 | Max-Minority tree (scratch) | `max_depth = 1`, chosen by 5-fold CV on the training set |
| 2 | Max-Minority forest (scratch) | 100 trees, bagging with `np.random.choice`, 1 random feature per node (`sqrt`), `max_depth = 2` (CV), majority vote |
| 3 | scikit-learn `DecisionTreeClassifier` | Gini, default settings (grows to depth 4, 9 leaves) |
| 4 | scikit-learn `RandomForestClassifier` | Gini, `n_estimators = 100`, default settings |

The hyperparameters were chosen only on the training set, so the test set was
never used to tune the models.

## 1. Quantitative evaluation (test set, 160 leaves)

| Model | Accuracy | Precision | Recall | FN | FP |
|---|---:|---:|---:|---:|---:|
| Max-Minority tree (scratch) | 0.9875 | 1.0000 | 0.9750 | 2 | 0 |
| Max-Minority forest (scratch) | 0.9875 | 1.0000 | 0.9750 | 2 | 0 |
| scikit-learn tree (Gini) | 0.9812 | 0.9873 | 0.9750 | 2 | 1 |
| **scikit-learn forest (Gini)** | **0.9938** | **1.0000** | **0.9875** | **1** | **0** |

![Confusion matrices](results/confusion_matrices.png)

On 160 leaves, one error moves accuracy by 0.6 points, so a single split is
not enough to rank the models. The 4 models were also evaluated with a
**repeated stratified 5-fold CV** (5 × 5 = 25 folds, 800 leaves). FN and FP
are summed over the 25 folds: each leaf is tested 5 times, so there are
2000 diseased and 2000 healthy predictions.

| Model | Accuracy (mean ± std) | Precision | Recall | FN total | FP total |
|---|---:|---:|---:|---:|---:|
| Max-Minority tree (scratch) | 0.9878 ± 0.0078 | 0.9901 | 0.9855 | 29 | 20 |
| Max-Minority forest (scratch) | 0.9883 ± 0.0075 | 0.9925 | 0.9840 | 32 | 15 |
| scikit-learn tree (Gini) | 0.9878 ± 0.0082 | 0.9896 | 0.9860 | 28 | 21 |
| **scikit-learn forest (Gini)** | **0.9900 ± 0.0068** | **0.9930** | **0.9870** | **26** | **14** |

## 2. Model behaviour

### Is the Max-Minority implementation close to scikit-learn?

Yes. In CV, the scratch tree and the scikit-learn tree have the same accuracy
(0.9878). The scratch forest is 0.17 points behind the scikit-learn forest.
These gaps are well below the spread between folds (std ≈ 0.7 points).

There are two reasons for this:

* **The features are almost linearly separable.** A single threshold
  `densite_pustules ≤ 0.18` already gives `P_split = 0.991` (Part 2). The
  best Max-Minority tree is a decision stump
  ([`results/arbre_max_minority.txt`](results/arbre_max_minority.txt)), and
  every model learns roughly the same boundary.
* **For two classes, Max-Minority = 1 − misclassification rate.** It looks
  for the same splits as Gini when one threshold clearly separates the
  classes. It differs in difficult nodes. Gini is *strictly concave*, so it
  rewards a split that makes the children purer even when their majority
  class does not change. Max-Minority is *piecewise linear*: such a split
  has zero gain, and many thresholds are tied (plateaus). As a result,
  Max-Minority builds coarser trees and gains little from depth. In CV, the
  scratch tree goes from 0.9875 (depth 1) to 0.9844 (depth 12). It
  overfits as soon as it goes deeper, because zero-gain splits are chosen
  somewhat arbitrarily ([`results/hyperparams.png`](results/hyperparams.png)).

![Hyperparameters](results/hyperparams.png)

### Why the random forest is more robust than a single tree

A tree has **high variance**: if a few training leaves change, the thresholds
and the predictions change. A forest averages B trees trained on different
**bootstrap samples** (bagging), and each node only sees a **random subset of
the features**. Both make the trees less correlated. For trees with variance
σ² and correlation ρ, the variance of their mean is
`ρσ² + (1 − ρ)σ²/B`. It decreases as B grows, while the bias stays the same.
The majority vote then smooths the decision boundary.

To measure this, each model was retrained on 30 random subsamples (70 %) of
the training set, and its predictions on the same test set were compared
(`results/stability.csv`):

| Model | Test accuracy (mean ± std) | Worst run | Leaves whose prediction changes | Prediction variance |
|---|---:|---:|---:|---:|
| Max-Minority tree (scratch) | 0.9879 ± 0.0032 | 0.9812 | 3 | 0.0028 |
| Max-Minority forest (scratch) | 0.9877 ± 0.0030 | 0.9812 | 2 | **0.0013** |
| scikit-learn tree (Gini) | 0.9821 ± 0.0055 | 0.9688 | 7 | 0.0052 |
| scikit-learn forest (Gini) | 0.9888 ± 0.0030 | 0.9812 | 3 | **0.0022** |

* The scikit-learn tree (grown until its leaves are pure) is the least
  stable. 7 test leaves change class from one training run to another, and
  its worst run drops to 96.9 %. Its forest halves the spread of the
  accuracy and divides the number of unstable leaves by more than 2.
* The scratch stump is already stable: it has high bias and low variance.
  The forest still halves its prediction variance (0.0028 → 0.0013).
* With **1 tree**, the forests reach only 0.977 (scikit-learn) and
  0.984 (scratch) in CV. They reach 0.989 by **25 trees** at the latest
  (5 for the scratch forest); beyond that, adding trees no longer changes
  anything (right panel above).
* With `max_depth = 1`, forests are worse than a single tree (0.980). With
  1 random feature per node, many stumps split on a weak feature
  (`rugosite`). A forest needs trees deep enough to correct each other.

Note: what is "systematic" is the **reduction of variance**, not a gain in
accuracy every time. In CV, the scratch forest has slightly better precision
than its tree (0.9925 vs 0.9901) but a slightly lower recall
(0.9840 vs 0.9855).

### Feature importance

![Feature importance](results/feature_importance.png)

| Feature | Max-Minority forest (purity gain) | scikit-learn forest (Gini MDI) | Permutation (recall) |
|---|---:|---:|---:|
| pct_rouille | 0.32 | 0.43 | 0.02 |
| rugosite | 0.31 | 0.19 | 0.03 |
| densite_pustules | 0.37 | 0.38 | **0.96** |

The importances built into the trees (MDI) spread the credit across the 3
features. `pct_rouille` and `densite_pustules` are strongly correlated (both
come from the rust mask), and a forest picks one or the other at random.
**Permutation importance** answers the useful question: "what do we lose if
this feature is scrambled?" Almost all of the recall depends on
`densite_pustules`, the personal feature from Part 1. Many small, scattered
pustules are the signature of the rust. `rugosite` is the weakest feature,
because healthy leaf veins also create gradients.

### The test errors

![Test errors](results/erreurs_test.png)

* **Corn_Common_Rust (21)**: the leaf is yellowed or lit with warm light. The
  whole leaf falls in the "rust" hue range (`pct_rouille = 1.00`), so the
  pustules form a single connected patch and `densite_pustules` collapses
  (0.02). Every model misses it. The scikit-learn forest gives it
  P(diseased) = 0.34.
* **Corn_Common_Rust (574)**: the pustules are tiny and dark, below the
  saturation/brightness thresholds of the HSV mask (`pct_rouille = 0.001`).
  The two scratch models miss it. Both scikit-learn models catch it, thanks
  to their splits on `rugosite` (40.9, a high value for a healthy leaf). The
  scikit-learn tree misses another diseased leaf (439) instead, and flags one
  healthy leaf (196) as diseased.

Both errors come from the **features** (the HSV mask), not from the
classifiers. That is where the system can improve (adaptive thresholds,
normalising the leaf colour), much more than by changing the model.

## 3. Agronomic discussion: which model to deploy in Madagascar?

The two errors do not cost the same:

* **False Negative (sick leaf declared healthy)**: no treatment is applied,
  *Puccinia polysora* spreads through its spores in the hot and humid areas
  of the island, and whole plots can be lost. This is the most serious error.
* **False Positive (healthy leaf declared sick)**: the farmer buys and sprays
  a fungicide for nothing. It is costly, but it can be recovered from.

The priority is therefore the **recall** = TP / (TP + FN), the share of sick
leaves that are detected. It should be maximised while keeping a high
**precision** = TP / (TP + FP), so that treatments are not wasted and
technicians keep trusting the tool.

**Recommendation: the scikit-learn random forest (Gini, 100 trees).**

* It has the **best recall**: 0.9875 on test (1 FN out of 80, versus 2 for the
  other three models) and 0.987 in CV, with the **fewest false negatives**
  (26, versus 28 to 32).
* Its **precision** is also the best: 1.000 on test (0 FP) and 0.993 in CV
  (14 FP, versus 15 to 21). It wastes the fewest treatments.
* It is the **most stable** model (lowest accuracy std in CV), which matters
  for field photos that will differ from the training set. Its vote also
  gives a probability, which can be used as an alert level.

This is the model saved in `models/model.pkl` and used by the Streamlit app.
The choice is made automatically from the CV recall (then F1), not from the
test set.

**Adjusting the alert threshold.** Lowering the threshold on P(diseased)
trades false positives for false negatives (`results/threshold.csv`, CV on
the training set, 1600 diseased predictions):

| Threshold | Recall | Precision | FN | FP |
|---:|---:|---:|---:|---:|
| 0.5 (default) | 0.9869 | 0.9918 | 21 | 13 |
| 0.4 | 0.9881 | 0.9881 | 19 | 19 |
| 0.3 | 0.9894 | 0.9784 | 17 | 35 |
| 0.2 | 0.9919 | 0.9695 | 13 | 50 |

During a high-risk period (rainy season, hot and humid areas), a threshold
of 0.3–0.4 is a reasonable compromise: fewer missed sick leaves, at the cost
of a few extra treatments. The app lets the technician choose this threshold.

**Limitations.** The images come from a public Kaggle dataset
(*Puccinia sorghi*, common rust), not from Malagasy fields with
*P. polysora*. Before an official deployment, the model must be validated
on local photos (lighting, varieties, other diseases such as leaf blight or
nitrogen deficiency), and its recall must be checked in real conditions.
