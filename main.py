"""
Entry point for the predictive pipeline.

Run with:
    python main.py

Week 7 flow (single model = config["model"]):
    load -> clean -> drop duplicates -> features/target -> lock the test set
    -> build_pipeline (preprocessing + model)
    -> score a no-model floor (dummy) on the same folds
    -> cross-validate on every metric (out-of-fold probabilities)
    -> if tuning.enabled: nested CV (honest tuned score) + tune once on all dev rows
    -> reports (per-fold metrics + tuning + confusion matrix + fairness)
    -> refit the final model on all development rows
    -> append this run to the scoreboard (results/runs.csv) and print the board

To compare several *tuned* models in one shot, run `python compare_models.py`.
The locked test set is set aside and NOT touched here.
"""
from datetime import datetime
import os
import tempfile
import shutil
import sys

import joblib
import yaml
import optuna
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.preprocessing import (
    clean_dataset,
    drop_duplicate_rows,
    split_features_target,
    split_dev_test,
)
from src.model import build_pipeline
from src.evaluate import (
    build_scorers,
    cross_validate_pipeline,
    cv_report,
    oof_classification_report,
    fairness_report,
)
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report
from src.results import save_run, save_scores


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    df_raw = load_data(config["data"]["path"])
    df_clean = clean_dataset(df_raw, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))

    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)
    labels = config["data"].get("target_labels")       # add from here
    if labels:
        y = y.map({name: i for i, name in enumerate(labels)})

    # From here on, every decision uses the development set only; the test set stays locked.
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
        X, y, extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )
    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                         random_state=cv_config.get("random_state") if shuffle else None)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    numeric_imputer = config["preprocessing"].get("imputation", {}).get("numeric_strategy", "median")
    anomaly_method = (config.get("anomaly") or {}).get("method", "none")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")
    print(f"Numeric imputer: {numeric_imputer}   |   encoder: {config['preprocessing']['encoder']}   |   anomaly: {anomaly_method}")

    # Week 8: feature selection (a learned step) and a cache folder so the fitted preprocessing
    # and selection are reused across tuning trials instead of refit every time.
    feature_selection = config.get("feature_selection")
    selection_on = bool(feature_selection and feature_selection.get("enabled", False))
    cache = tempfile.mkdtemp()
    if selection_on:
        print(f"Feature selection: vote(min_votes={feature_selection.get('min_votes')})"
              f"{' (tuned)' if config.get('tuning', {}).get('enabled') else ''}")

    pipeline = build_pipeline(config["preprocessing"], config["model"], feature_selection, memory=cache,
                              anomaly_config=config.get("anomaly"))
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = dict(search_spaces[model_type])
        if selection_on:
            # tune how many votes a feature needs, together with the model (nested CV = honest)
            search_space = {**search_space, **feature_selection.get("search_space", {})}
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = StratifiedKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

        # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, n_jobs=n_jobs,
        )
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += "\n\n" + oof_classification_report(y_dev, oof_proba)
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"])

    pipeline.fit(X_dev, y_dev)

    # Which features the deployed model actually uses (all of them when selection is off).
    prep_names = pipeline.named_steps["prep"].get_feature_names_out()
    if "anomaly" in pipeline.named_steps:
        prep_names = pipeline.named_steps["anomaly"].get_feature_names_out(prep_names)
    if "select" in pipeline.named_steps:
        kept = list(prep_names[pipeline.named_steps["select"].get_support()])
        selection_desc = f"vote(min_votes={pipeline.named_steps['select'].min_votes})"
    else:
        kept = list(prep_names)
        selection_desc = "none"
    print(f"\nFeatures kept ({len(kept)} of {len(prep_names)}): {kept}")

    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    report += ("\n" + refit + f"\nFeature selection: {selection_desc}"
               + f"\nFeatures kept ({len(kept)} of {len(prep_names)}): {kept}\n")

    row = {"run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "feature_selection": selection_desc, "anomaly": anomaly_method,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "imputer": numeric_imputer,
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "feature_selection", "anomaly", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    # Week 13: explain the final model (global rankings + the chosen people), saved as images and text.
    explain_config = config.get("explain", {})
    if explain_config.get("enabled", False):
        from src.explain import explain_global, explain_rows
        explain_dir = os.path.join(config.get("output", {}).get("results_dir", "results"), f"explain_{run}")
        ids = df_clean[config["diagnostics"]["id_column"]].loc[X_dev.index]
        report += explain_global(pipeline, X_dev, y_dev, cv, config, explain_dir)
        rows_to_explain = X_dev[ids.isin(explain_config.get("ids", [])).to_numpy()]
        rows_to_explain.index = ids[rows_to_explain.index]
        report += explain_rows(pipeline, X_dev, rows_to_explain, config, explain_dir)
        print(f"Explanations saved to {explain_dir}")

    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")
    shutil.rmtree(cache, ignore_errors=True)

    # Week 10: persist the final fitted pipeline so predict.py can score new people without retraining.
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder is gone; the saved model doesn't need it
    joblib.dump(pipeline, model_path)
    print(f"Saved fitted pipeline -> {model_path}")


if __name__ == "__main__":
    main()
