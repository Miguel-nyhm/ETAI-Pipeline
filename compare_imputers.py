"""
compare_imputers.py — corrected paired t-test across imputer runs.

After running main.py once per `numeric_strategy` (median, knn, iterative, random_forest,
tuning off), this reads the per-fold scores those runs left in the scoreboard and compares
each imputer against a baseline (median by default) with the Nadeau-Bengio corrected paired
t-test. Folds share most of their training rows, so their scores are correlated and a plain
t-test is overconfident; the correction inflates the variance by val/train rows per fold
(1 / (k - 1) for k-fold). A difference is only trustworthy at p < 0.05.

    python compare_imputers.py                                            # results/runs.csv, baseline = median
    python compare_imputers.py --scoreboard results_multiclass/runs.csv   # the 3-class board
    python compare_imputers.py --baseline knn
"""
import argparse

import pandas as pd

from src.evaluate import corrected_paired_test


def main():
    parser = argparse.ArgumentParser(description="Corrected paired t-test across imputer runs.")
    parser.add_argument("--scoreboard", default="results/runs.csv", help="the runs.csv to read")
    parser.add_argument("--baseline", default="median", help="imputer the others are compared against")
    parser.add_argument("--metric", default=None, help="selection metric to filter on (default: the newest run's)")
    args = parser.parse_args()

    runs = pd.read_csv(args.scoreboard)
    if "imputer" not in runs.columns:
        raise SystemExit("No 'imputer' column in the scoreboard — re-run main.py after the week-10 changes.")

    metric = args.metric or runs.iloc[-1]["metric"]
    board = runs[runs["metric"] == metric]
    fold_cols = [c for c in board.columns if c.startswith("fold_")]
    k = len(fold_cols)
    ratio = 1 / (k - 1)                                  # Nadeau & Bengio: val/train rows per fold

    # the most recent run of each imputer on this board
    latest = board.dropna(subset=["imputer"]).drop_duplicates("imputer", keep="last").set_index("imputer")
    if args.baseline not in latest.index:
        raise SystemExit(f"No '{args.baseline}' run found. Imputers present: {list(latest.index)}")

    base = latest.loc[args.baseline, fold_cols].to_numpy(dtype=float)
    print(f"scoreboard: {args.scoreboard}   metric: {metric}   folds: {k}   "
          f"baseline: {args.baseline} ({base.mean():.4f})\n")
    print(f"{'imputer':16s}{'mean':>8s}{'diff':>9s}{'wins':>7s}{'p':>8s}")
    for name in latest.index:
        scores = latest.loc[name, fold_cols].to_numpy(dtype=float)
        if name == args.baseline:
            print(f"{name:16s}{scores.mean():>8.4f}{'—':>9s}{'—':>7s}{'—':>8s}")
            continue
        r = corrected_paired_test(scores, base, test_train_ratio=ratio)
        flag = " *" if r["p_value"] < 0.05 else ""
        print(f"{name:16s}{scores.mean():>8.4f}{r['mean_diff']:>+9.4f}{r['wins']:>7s}{r['p_value']:>8.3f}{flag}")
    print("\n* difference from baseline is significant at p < 0.05 (corrected paired t-test).")


if __name__ == "__main__":
    main()
