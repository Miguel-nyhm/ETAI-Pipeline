"""
predict.py — score new people with the model saved by main.py.

Week 10. At the end of a run, main.py refits the best pipeline on all development
rows and saves it to `output.model_path` (default models/model.joblib). This script
loads that fitted pipeline and predicts a new CSV from the terminal, with NO training:
the new file is cleaned with the same rules as training (but NOT de-duplicated — at
prediction time every row needs an answer), then run through the saved pipeline.

    python predict.py data/compas_new_people.csv predictions.csv

The saved file holds the whole fitted Pipeline (every median, category mean and scaling
value learned in training), so a new person goes through exactly the same steps with the
same learned values; nothing is re-learned on the new data.
"""
import argparse

import joblib
import pandas as pd
import yaml

from src.preprocessing import clean_dataset, split_features_target


def predict(df: pd.DataFrame, pipeline, config: dict) -> pd.DataFrame:
    """Return the id, the probability of the positive class and the prediction (at 0.5) for every row."""
    clean = clean_dataset(df, config["diagnostics"])
    X, _, _ = split_features_target(clean, config["data"], config["preprocessing"]["mnar_indicator_sources"])
    probability = pipeline.predict_proba(X)[:, 1]
    return pd.DataFrame({"id": df[config["diagnostics"]["id_column"]],
                         "probability": probability,
                         "prediction": (probability >= 0.5).astype(int)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    args = parser.parse_args()

    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    pipeline = joblib.load(config["output"]["model_path"])
    predictions = predict(pd.read_csv(args.input), pipeline, config)
    predictions.to_csv(args.output, index=False)
    print(f"{len(predictions)} rows predicted -> {args.output}")
