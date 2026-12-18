"""Part 2 - Max-Minority purity and best-split search.

P(t)     = max_c n_c / N                       (share of the majority class)
P_split  = |G|/N * P(G) + |D|/N * P(D)         (weighted purity of a split)
The best threshold is the one that MAXIMISES P_split.
"""
import argparse

import numpy as np


def purete(y):
    """Max-Minority purity of a node: proportion of its majority class."""
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    n1 = np.count_nonzero(y == 1)
    return max(n1, y.size - n1) / y.size


def trouver_meilleur_split(X_column, y):
    """Test every threshold of one feature and return (best_threshold, best_P_split).

    Candidate thresholds are the midpoints between consecutive unique values.
    Returns (None, purete(y)) when the column has a single unique value.
    """
    x = np.asarray(X_column, dtype=float)
    y = np.asarray(y, dtype=int)
    n = x.size

    # Step 1: sort the data by feature value
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]

    # Step 2: initialise the best threshold / purity
    best_seuil, best_purete = None, purete(y)
    if n < 2:
        return best_seuil, best_purete
    best_purete = -1.0

    # Running count of class 1 on the left: each split is evaluated in O(1)
    # instead of recounting both groups (the "optimised" brute force).
    cum1 = np.cumsum(y)
    total1 = cum1[-1]

    # Step 3: scan the candidate thresholds
    for i in range(n - 1):
        if x[i] == x[i + 1]:
            continue                       # not a boundary between unique values
        n_g = i + 1                        # |G|: elements x <= threshold
        n_d = n - n_g                      # |D|: elements x  > threshold
        g1 = cum1[i]                       # class-1 count in G
        d1 = total1 - g1                   # class-1 count in D

        p_g = max(g1, n_g - g1) / n_g      # P(G)
        p_d = max(d1, n_d - d1) / n_d      # P(D)
        p_split = n_g / n * p_g + n_d / n * p_d

        if p_split > best_purete:          # strict ">": first best threshold kept
            best_purete = p_split
            best_seuil = (x[i] + x[i + 1]) / 2

    # Step 4: return the optimal threshold and its purity
    if best_seuil is None:                 # constant column: no split possible
        return None, purete(y)
    return float(best_seuil), float(best_purete)


def main():
    """Demo: best Max-Minority split of each feature on the whole dataset."""
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="features.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    y = df["label_malade"].to_numpy()
    features = [c for c in df.columns if c not in ("ID_image", "label_malade")]

    print(f"Root purity P(t) = {purete(y):.3f}  (N={len(y)})\n")
    print(f"{'feature':18s} {'threshold':>12s} {'P_split':>8s}")
    for name in features:
        seuil, p = trouver_meilleur_split(df[name].to_numpy(), y)
        print(f"{name:18s} {seuil:12.5f} {p:8.3f}")


if __name__ == "__main__":
    main()
