## Student Number and Name

Number:20260658

Name:Miguel Guerreiro

## WEEK 13 — Explaining the model

The pipeline can now say *why* it gives each person their probability. A new `src/explain.py` runs after the final refit and writes two kinds of explanation to `results/explain_<run>/`: **global** (which features the model leans on overall) and **local** (why one named person got their score). It's config-gated, so defaults leave every earlier run untouched.

```yaml
explain:
  enabled: true
  n_rows: 1000          # development rows SHAP summarises for the global view
  n_background: 100     # rows that define "the average person"
  n_repeats: 5          # permutation-importance shuffles per column and fold
  lime_num_features: 5  # features LIME's local model may use
  ids: [9783, 2656]     # people explained one-by-one
```

**What changed.** `src/explain.py` (permutation importance, SHAP via `TreeExplainer` on probabilities, LIME on the original columns, plus the plots); an `explain` section in `config.yaml`; a block in `main.py` after the scoreboard that saves the plots and writes both global rankings and the chosen people into the run report; `shap`, `lime` and `matplotlib` added to `requirements.txt`. Three tools, three different questions: **permutation importance** asks *how much does the score drop if I shuffle this column?* (global, calls the whole pipeline on each fold's validation rows); **SHAP** asks *how much does each feature push this prediction away from the average?* (it opens the model, so it sees features *after* preprocessing; local, averaged for the global view); **LIME** asks *what simple local rule mimics the model around this one person?* (fits a small weighted linear model and reports its fidelity R²).

**Two notes on scope.** Feature selection is off, so all 10 features show. And the time-series week (**W12**) added *nothing* to the pipeline — it was a leakage checklist for the **project** (split in time, never shuffle, build lag features only from the past), with no new pipeline step.

### Global — the three features that matter most (required step 3)

| feature | permutation importance (drop in roc_auc) | mean \|SHAP\| (change in probability) |
|---|---|---|
| **priors_count** | 0.146 | 0.140 |
| **age** | 0.046 | 0.062 |
| **age_cat** | 0.018 | 0.055 |

**Same three features, in the same order.** `priors_count` dominates both measures by a wide margin, with `age` second and `age_cat` third. The two methods ask different questions — one about *accuracy*, one about *moving the probability* — but they agree at the top because these three genuinely carry the model and their effects are large.

They stop agreeing lower down, and `age_cat` already shows why: its mean |SHAP| (0.055) is nearly as big as `age`'s, yet its permutation importance (0.018) is small. `age` and `age_cat` encode the same thing, so shuffling `age_cat` alone barely dents accuracy — the model falls back on `age` for the overlap — but `age_cat` still *moves* individual probabilities, which SHAP credits. Same for `sex` and `juv_other_count`: a tiny roc_auc drop but a non-zero SHAP. Permutation importance discounts a feature whose information is duplicated elsewhere; SHAP shares the credit between them. So the headline agrees and the tail doesn't — which is exactly what you'd expect from two tools measuring two different things.

### Two people, in plain words (required step 4)

**Person 9783 — high risk, probability 0.85.** Starting from the average person (0.49):
- *SHAP:* a high `priors_count` is the big push up (+0.19), being in the youngest age band adds +0.10, and a young `age` adds +0.04.
- *LIME* (fidelity R² **0.68**): `priors_count > 4` → +0.37, `age ≤ 25` → +0.14, `age_cat = Less than 25` → +0.13.
- **They agree:** many prior offences and being young drive the high score. LIME's fidelity (0.68) is reasonable, so its local rules can be trusted for this person.

**Person 2656 — low risk, probability 0.17.**
- *SHAP:* an older `age` is the big pull down (−0.15), few `priors_count` −0.11, and the older age band −0.05.
- *LIME* (fidelity R² **0.23**): `priors_count ≤ 2` → −0.17, `age > 42` → −0.14, `juv_fel_count ≤ 0` → −0.12.
- **They agree on the story** — older with a clean record → low risk — and even on the top two drivers. But LIME's fidelity here is only 0.23: the straight-line local model fits this neighbourhood poorly, so trust the *direction* and the *ranking*, not the exact weights.

**Is LIME's fidelity high enough?** It depends on the person: 0.68 for 9783 (usable), 0.23 for 2656 (weak). That's the honest answer — LIME is a *local approximation*, and how good it is varies case by case, which is why it reports R² at all. Where it's low, I lean on SHAP, which is exact for this tree model. Both tools agree on the *direction* for both people, so the explanation holds; LIME just adds trustworthy precision only when its fidelity says so.

*(Numbers from a 5-fold, tuning-off run with `anomaly.method: none`; the plots land in `results/explain_<run>/`, which is git-ignored.)*

## WEEK 11 — Anomaly detection

This week the pipeline can measure *how unusual* each person is and hand that to the model as a feature. A new `AnomalyScore` step fits a detector — **Isolation Forest** (global: who's far from everyone?) or **LOF** (local: who sits in a sparser spot than their neighbours?) — on each fold's training rows and appends one column, `anomaly_score`. It sits right after preprocessing, before feature selection, switched in `config.yaml`:

```yaml
anomaly:
  method: "none"     # none | isolation_forest | lof
  n_neighbors: 20    # lof: must be larger than the biggest group of identical rows (COMPAS has 14)
```

**What changed.** `AnomalyScore` is a scikit-learn transformer in `src/preprocessing.py` (like `VoteSelector`): `fit` learns the detector on the training rows, `transform` scores any rows, so it runs unchanged in CV and on new people. `build_pipeline()` takes an `anomaly_config` and inserts the step after `prep`; `main.py` passes it and logs the method to `runs.csv` and the report header. `predict.py` needs nothing — the saved pipeline already carries the fitted detector. (One subtlety: LOF needs `novelty=True` to score new rows, and on its own training rows it uses `negative_outlier_factor_` so a point isn't counted as its own neighbour — handled in `fit_transform`.)

**My guess, before running.** The theory separates *invalid* (age 150 → already turned into a gap), *extreme* (38 priors, but valid), and *anomalous* (each value plausible, the *combination* rare). So the real question: do the unusual people reoffend more? I checked the scores against the actual label first:

| detector | overall reoffend | top-5% most unusual | everyone else | corr(score, reoffend) |
|---|---|---|---|---|
| Isolation Forest | 45.1% | **58.3%** | 44.4% | +0.08 |
| LOF | 45.1% | 51.6% | 44.7% | +0.02 |

Global outliers (Isolation Forest) *do* reoffend more — but the score's correlation with the label is tiny, and LOF's local outliers barely differ from average. And the unusualness that matters (many priors / juvenile records) is already in the features XGBoost sees. So I guessed: **the score won't help, and LOF might even hurt.**

**The result** (three runs, tuning off, 5-fold, corrected paired t-test):

| roc_auc | mean | diff vs none | p |
|---|---|---|---|
| **none** | 0.7240 | — | — |
| isolation_forest | 0.7204 | −0.0036 | 0.294 |
| lof | 0.7186 | −0.0054 | **0.022** |

Guess confirmed. Isolation Forest is statistically indistinguishable from no score (p = 0.29) and even drifts slightly *down*; **LOF is significantly worse** (p = 0.022, lower in all five folds). The score is redundant: the "unusualness" that tracks reoffending lives in features the model already uses, so the extra column adds more noise than signal — and LOF's outliers are young, low-prior people parked next to tight clusters of near-identical rows, who reoffend near the baseline, so its column points at the wrong thing. **Default stays `method: none`** — the capability is there, it just doesn't earn its place on COMPAS.

## WEEK 10 — Missing data

Imputation used to be hardcoded to the median, buried in `build_preprocessor`. Now it's a config switch — `numeric_strategy` picks one of five imputers, from a plain mean up to MICE and missForest. One line in `config.yaml`:
```yaml
preprocessing:
  imputation:
    numeric_strategy: "median"   # median | mean | knn | iterative | random_forest
    n_neighbors: 5               # knn
    max_iter: 10                 # iterative, random_forest
    n_estimators: 50             # random_forest (trees per column)
```

| `numeric_strategy` | scikit-learn | the idea |
|---|---|---|
| `median` · `mean` | `SimpleImputer` | the baseline to beat (default) |
| `knn` | `KNNImputer` | fill from the *k* most similar complete rows |
| `iterative` | `IterativeImputer` | **MICE** — each column regressed on the others; one completed dataset |
| `random_forest` | `IterativeImputer(RandomForestRegressor())` | **missForest** — the same loop, a random forest per column |

MICE and missForest are literally the *same* scikit-learn object (`IterativeImputer`); only the per-column regressor changes.

**What changed.** `src/preprocessing.py` got a `_NUMERIC_IMPUTERS` registry, and `build_preprocessor()` now scales numeric columns *before* imputing. The imputer is printed, saved in the report header and logged to `runs.csv`.

**Why scale first?** KNN/MICE/missForest compare columns to each other, so they need everything on one scale or the widest-range column dominates. For the default median it changes nothing — XGBoost is a tree, trees only care about value *order*, and rescaling doesn't touch that. So the new imputers work right and the old median run is untouched.

**Why features only, never the label.** Imputing by class looks great (ROC 0.724 → 0.790) but it's just leakage — the filled value *is* the label — and there's no label at prediction time anyway. So every imputer here learns from features only.

The catch: these methods only beat the median if they can *see* a column that predicts the gap. In the notebook probe, letting the imputer see `age_cat` roughly **halves** the error on `age`; with only the five numeric columns (which barely predict each other) they've got nothing to work with — so I didn't expect them to help here.

**And they didn't.** Ran all four (tuning off, 5-fold) and compared with the corrected paired t-test (`compare_imputers.py`):

| vs `median` (roc_auc) | mean | diff | p |
|---|---|---|---|
| **median** | 0.7240 | — | — |
| knn | 0.7252 | +0.0012 | 0.632 |
| iterative (MICE) | 0.7237 | −0.0002 | 0.933 |
| random_forest (missForest) | 0.7232 | −0.0008 | 0.545 |

Nothing beats median (p ≥ 0.6 everywhere), so **I keep median** — the others cost way more and buy nothing. They'd only pull ahead if they could see a column like `age_cat` (that's Challenge B2).

**Saving the model and predicting new people.** A run used to refit the best pipeline on all development rows and then throw it away. Now `main.py` saves that fitted pipeline to `models/model.joblib` (`output.model_path`), and a new `predict.py` loads it to score a CSV of new people from the terminal — with no training:
```bash
python main.py                                                # trains, evaluates, saves models/model.joblib
python predict.py data/compas_new_people.csv predictions.csv  # 20 rows in -> 20 rows out
```
The output has one row per input row: `id`, `probability` (of reoffending) and `prediction` (at the 0.5 threshold). The saved file is the *whole fitted Pipeline* — every median, category mean and scaling value learned in training — so a new person goes through exactly the same steps with the same learned values, and nothing is re-learned on the new data. `predict.py` cleans the new file with the training rules but **does not** drop duplicates (every row needs an answer), which is why all 20 new people come out with a prediction — including one with `priors_count = "?"`, one with no `age`, one with a charge degree `"X"` never seen in training, and the same person listed twice. `models/` and `predictions.csv` are git-ignored (generated, not source).

## WEEK 9 — Beyond COMPAS

This week the pipeline had to leave COMPAS's binary target behind. Of the teacher's two options (new dataset / new kind of target) I took **Option B: a new kind of target** — predicting COMPAS's own three-level risk label `score_text` (**Low / Medium / High**) instead of binary `two_year_recid`. Same data, same framework; the point was to find every place the pipeline had quietly assumed *two* classes and make it class-count-agnostic, without breaking the binary run.

**How to run it.** The multiclass setup lives in its own config so the original stays untouched:
```bash
python main.py config_multiclass.yaml      # 3-class score_text, writes to results_multiclass/
python main.py                             # original binary run, unchanged
```
`main.py` now reads the config path as an argument (defaulting to `config.yaml`) and maps the string labels to integers 0/1/2 via a new `data.target_labels` key. `config_multiclass.yaml` switches the target to `score_text`, drops `decile_score` and `two_year_recid` (both leak the answer), uses one-hot encoding (which sidesteps per-class target encoding), and ranks on `roc_auc_ovr` with macro-averaged metrics. Everything writes to `results_multiclass/` so the two targets never overwrite each other.

**What broke, why, and how it was fixed.** I changed one thing at a time and ran after each, logging every crash. Three of the bugs were *silent* — they don't raise an error, they just compute the wrong thing on three classes:

| # | What broke | Why | Fix |
|---|---|---|---|
| 1 | XGBoost refused to fit — `ValueError` on string labels | `XGBClassifier` needs integer classes 0/1/2, not `"Low"/"Medium"/"High"` | map the target through `data.target_labels` in `main.py` |
| 2 | *(silent)* out-of-fold probabilities came out as a single column | `predict_proba(...)[:, 1]` hard-codes "the positive class" — fine for 2 classes, wrong for 3 | branch: 1-D `[:, 1]` when 2 classes, the full probability matrix when more (`evaluate.py`, `tuning.py`) |
| 3 | `ValueError: Shape of passed values (3,3), indices imply (2,2)` | the confusion matrix was built for a fixed 2×2 | `argmax` over the probability matrix + labels read from the data (`oof_classification_report`) |
| 4 | `ValueError: expected a 1d array, got an array with shape (5771, 3)` in the fairness report | FPR was defined as "predicted positive while truly negative" — a binary idea | redefine FPR as "predicted the top class while not truly in it", `argmax` the predictions, drop the COMPAS-score comparison (COMPAS has no 3-class column to compare against) |
| 5 | *(silent)* the feature selector's L1 voter only looked at class 0 | `lasso.coef_[0]` is the whole coefficient vector when binary, but only the *first class's* row when multiclass | `np.abs(lasso.coef_).max(axis=0)` — a feature counts if it's non-zero for *any* class |
| 6 | `ValueError: 'liblinear' solver does not support multiclass` | `liblinear` is binary-only | branch the solver: `liblinear` for 2 classes, `saga` for 3+ |
| 6b | *(silent)* `FutureWarning` + "penalty=l1 with l1_ratio=0.0" — L1 was being overridden to L2 | `penalty="l1"` is deprecated in scikit-learn 1.8 and was silently ignored | set `l1_ratio=1.0` instead, the supported way to ask for pure L1 |

The thread running through all of these is a single buried assumption: that a classification problem has *one positive class*. It hides in the probability slice (`[:, 1]`), the 0.5 threshold, the 2×2 confusion matrix, the fairness FPR, and even the L1 selector's `coef_[0]`. Four of those crash loudly on three classes; two don't — they'd have handed me a plausible-looking but wrong number. The hardest part of "beyond COMPAS" wasn't reading the error messages, it was trusting that the *silent* spots existed and going to find them.

**Does it work?** XGBoost on the three-level target, same five folds, floor is the majority-class dummy:

<!-- selection metric: roc_auc_ovr · onehot · 30 trials · 5 outer x 5 inner folds · random_state=42 -->
| XGBoost (multiclass) | roc_auc_ovr | accuracy | macro-F1 |
|---|---|---|---|
| No-model floor (dummy) | 0.500 | — | — |
| Default hyperparameters | 0.749 ± 0.011 | 0.619 | 0.508 |
| Tuned (nested CV) | **0.757 ± 0.009** | **0.630** | 0.519 |

roc_auc_ovr clears the 0.75 target and accuracy sits right at 0.63, both comfortably above the 0.500 floor. Macro-F1 (0.519) is the one number that stays low, and the confusion matrix says exactly why — it's one class dragging the average down:

| true ↓ / predicted → | Low | Medium | High | recall | F1 |
|---|---|---|---|---|---|
| **Low** (3118) | 2816 | 207 | 95 | 0.90 | 0.78 |
| **Medium** (1531) | 929 | 349 | 253 | 0.23 | **0.30** |
| **High** (1122) | 384 | 267 | 471 | 0.42 | 0.49 |

**Medium is by far the hardest class** — recall 0.23, meaning the model catches barely one truly-Medium person in four, and pushes 61% of them (929 of 1531) into Low. That's the squishy-middle problem: Low and High sit at the ends of the risk scale with distinctive feature signatures (few priors + older vs many priors + young), but Medium has no profile of its own, so the model — rewarded for overall accuracy — mostly collapses it onto the nearest confident class. Because macro-F1 weights all three classes equally, that one weak class alone holds the macro score under the Low/High average. The fairness gap also survives the reframing: the predicted-High false-positive rate is 0.11 for African-American defendants against 0.05 for Caucasian — the same ~2× disparity the binary model showed.

One honest detail on the scoreboard: the tuned run's line reads `vote(min_votes=1)`, not the `2` in the config. That isn't a mismatch — nested CV *tunes* `min_votes` alongside the model and chose 1 (keep more features), which is the whole point of tuning it honestly rather than fixing it by hand.

**The binary run is untouched — proven, not assumed.** Every fix branches on the number of classes, so the original COMPAS pipeline had to come out byte-for-byte identical. It does: re-running the binary feature-selection config after all six changes reproduces the pre-Week-9 run to full floating-point precision — every fold, every tuned hyperparameter (mean `0.7249663763989602`; folds `0.72386 / 0.70295 / 0.73152 / 0.72335 / 0.73415`, identical in both runs). That byte-identical match is the real proof that "make it handle three classes" didn't quietly cost anything on two.

## WEEK 8

Added **XGBoost** (`XGBClassifier`) and **feature selection** as a learned Pipeline step. The selector (`VoteSelector`) keeps the features that at least `min_votes` of three models back — a random forest and gradient boosting (above-average importance) and an L1 logistic regression (non-zero coefficient). It is fitted on each fold's training rows only (never before the split), and `min_votes` is tuned together with the model under nested CV. XGBoost adds brakes the earlier boosters don't have — `gamma` (minimum gain to split), `min_child_weight` (minimum leaf weight) and `reg_alpha`/`reg_lambda` (L1/L2) — plus native missing-value handling.

**Does feature selection pay off?** XGBoost tuned, with and without selection, on the same five folds:

<!-- selection metric: roc_auc · 30 trials · 5 outer x 5 inner folds · random_state=42 -->
| XGBoost (tuned, nested CV) | ROC-AUC | Features kept | Chosen hyperparameters (abridged) |
|---|---|---|---|
| With selection (`min_votes` tuned → 1) | 0.725 ± 0.013 | 2 of 10: `age`, `priors_count` | max_depth=3, lr=0.23, min_child_weight=1.8, gamma=4.0, reg_lambda=0.08, reg_alpha=0.05, subsample=0.57, colsample=0.63, n_estimators=92 |
| Without selection | 0.728 ± 0.015 | all 10 | max_depth=7, lr=0.11, min_child_weight=28, gamma=4.1, reg_lambda=0.24, subsample=0.85, colsample=0.56, n_estimators=94 |

Corrected paired t-test (Nadeau–Bengio), with − without: **mean difference −0.003, wins 2/5 folds, t = −0.89, p = 0.42**.

Feature selection drops 8 of the 10 columns and the tuned score falls only from 0.728 to 0.725 — a 0.003 gap, smaller than the ~0.015 fold-to-fold std, and the corrected test confirms it isn't significant (p = 0.42). So the two-feature model (`age` + `priors_count`) is statistically **as good as** the full one. Even with `min_votes` tuned down to 1, only those two features got any votes at all — the other eight carry almost no signal. I'd keep selection as a legitimate option when a simpler, more explainable model matters (two inputs instead of ten, at no measurable cost in ROC-AUC), but I wouldn't claim it improves accuracy: on COMPAS the signal is just "more priors, younger," which XGBoost finds with or without the selector. One telling detail — without selection, XGBoost leans harder on its own brakes to tame the noise columns (`min_child_weight` jumps from ~2 to 28, `max_depth` from 3 to 7), regularization doing the job the selector would have done up front.

## WEEK 7

Evaluation moved from a single accuracy number to **eight metrics computed from out-of-fold probabilities**, with **ROC-AUC** as the selection metric (what tuning maximises and what the board ranks by). Every model so far is scored on the same five folds, untuned and tuned (nested CV), against a no-model floor (a dummy). `results/runs.csv` keeps one row per run.

<!-- selection metric: roc_auc · 8 metrics · 5 outer x 5 inner folds · 30 trials · random_state=42 -->
| Model | Untuned ROC-AUC | Tuned ROC-AUC (nested) | Chosen hyperparameters |
|---|---|---|---|
| Dummy (floor) | 0.500 | — | — |
| Logistic regression | 0.718 | — | — |
| Naive Bayes | 0.685 | — | — |
| Decision tree | 0.610 | 0.717 ± 0.017 | max_depth=5, min_samples_leaf=115, criterion=gini |
| Random forest | 0.684 | 0.725 ± 0.015 | max_depth=24, min_samples_leaf=34, max_features=0.5 |
| Oblique random forest | 0.685 | 0.726 ± 0.015 | tree__max_depth=12, tree__min_samples_leaf=87, project__n_components=8 |
| AdaBoost | 0.723 | 0.727 ± 0.015 | estimator__max_depth=4, n_estimators=55, learning_rate=0.167 |
| Gradient boosting | 0.727 | 0.727 ± 0.014 | n_estimators=426, learning_rate=0.012, max_depth=3, min_samples_leaf=2, subsample=0.766 |
| HistGradientBoosting | 0.717 | 0.728 ± 0.016 | max_iter=92, learning_rate=0.095, max_leaf_nodes=6, min_samples_leaf=84, l2_regularization=0.0008 |

**Selection metric — ROC-AUC.** I rank on ROC-AUC because it scores how well the model *orders* people by risk across every threshold, rather than its accuracy at one arbitrary 0.5 cut-off, and because it isn't distorted by the class imbalance (~45% reoffend) the way raw accuracy is. It's also the one metric every model exposes through `predict_proba`, so the whole board compares on equal terms; the operating threshold (recall vs precision) is a separate, later choice.

The three boosters sit at the top (HistGradientBoosting 0.728, gradient boosting and AdaBoost 0.727), but their lead over tuned logistic regression (0.718) and the random forests (0.725–0.726) is smaller than the ~0.015 fold-to-fold std, so no model is convincingly ahead — I'd report **HistGradientBoosting at 0.728 ± 0.016**, while noting a plain logistic regression is within noise of it and far cheaper to fit and explain. Tuning helps the high-variance models most (the lone decision tree jumps 0.610 → 0.717, the forests ~0.68 → ~0.73) and barely moves the already-regularised boosters. Every model clears the 0.500 floor comfortably; Naive Bayes (0.685) is the weakest real model, as its "features independent given the class" assumption is wrong for these correlated counts.

## WEEK 5/6

<!-- nested CV, accuracy, 30 trials, 5 outer x 5 inner folds, random_state=42 -->
| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | — | — | — |
| Decision tree | 0.610 ± 0.018 (+0.085) | 0.672 ± 0.017 (+0.013) | 0.679 | max_depth=6, min_samples_leaf=101, criterion=gini |
| Random forest | 0.650 ± 0.019 (+0.082) | 0.681 ± 0.015 (+0.009) | 0.683 | max_depth=22, min_samples_leaf=42, max_features=0.5 |
| Oblique random forest | 0.647 ± 0.011 (+0.114) | 0.679 ± 0.013 (+0.013) | 0.683 | estimator__tree__max_depth=6, estimator__tree__min_samples_leaf=3, estimator__project__n_components=5 |
| AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.017 (+0.004) | 0.684 | estimator__max_depth=4, n_estimators=220, learning_rate=0.0251 |

AdaBoost gives the best honest score (0.682 tuned nested CV), with the random forest (0.681) and oblique forest (0.679) just behind; all three beat the tuned decision tree and logistic regression (~0.672). But every lead is smaller than the ~0.013–0.017 fold-to-fold std, so no model is convincingly ahead — I'd report **AdaBoost at 0.682 ± 0.017**, noting its edge over logistic regression is within the noise. The chosen hyperparameters match how each model controls overfitting: the lone decision tree must stay shallow (`max_depth=6`) or it overfits, whereas the random forest can afford deep trees (`max_depth=22`) because averaging over bootstrap samples tames the variance; AdaBoost prefers slightly deeper base trees (depth 4) but a very small learning rate (0.025), i.e. many small corrective steps. The oblique forest does **not** beat the ordinary one here: COMPAS's features are counts and encoded categories where the signal is mostly "more priors, younger" — something axis-aligned splits already capture — so random linear combinations buy nothing.


## WEEK 4

Evaluation moved from a single train/test split (weeks 2–3) to stratified 5-fold cross-validation, with a 20% test set now locked away. The difference is reliability: a single split gave one number that swung several points depending on the seed, while CV reports a stable mean ± std over five folds. Under CV, logistic regression scores 0.672 ± 0.013 (gap +0.003), the decision tree 0.610 ± 0.018 (gap +0.085), and the new random forest 0.650 ± 0.018 (gap +0.083), all comfortably above the dummy baseline's 0.549. Logistic regression remains the best model and generalizes cleanly; the tree and forest overfit (large train–validation gaps) and the forest, though more powerful in principle, doesn't beat the simple linear model out of the box. The headline is that cross-validation didn't change which model wins, but it tells us how much to trust that answer — and that the single-split scores from earlier weeks were one lucky (or unlucky) draw, not a dependable estimate.

## WEEK 3

After this week's changes we see a drop in test accuracy in both logistic regression and decision trees. This is actually a healthier result since after cleaning the data, we have dropped duplicate rows which were probably inflating the week 2's test accuracy. We also have fewer rows after dropping all the new NaN rows. And we are still missing the preprocessing of the data which actually might improve the accuracy. After canonicalizing, we do get real groups now and clean comparisons between our model's fpr and COMPAS's fpr scores.

Logistic regression: test accuracy 0.655 (near zero train-test gap)
Decision tree: test accuracy 0.607 (0.192 gap)

Logistic regression still is the best model and the decision tree still overfits. Cleaning the data does not fix overfitting.

## WEEK 2

Logistic regression is the better model, and the decision trees model overfits. We got a 0.829 train accuracy on the trees but a test accuracy of 0.626. On the other hand logistic regression sits at 0.679 train/0.678 test with almost no gap.

The tree grows until it memorises the training data, so the high training score doesn't survive contact with unseen data. Logistic regression is a simpler and more stable model, so it generalises.


## Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline (optional config path as 1st argument)
├── config.yaml             # all tunable settings live here (binary target: two_year_recid)
├── config_multiclass.yaml  # week 9: 3-class score_text target (Low/Medium/High)
├── requirements.txt
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning + train/test split
│   ├── model.py             # model construction
│   ├── evaluate.py         # accuracy metrics + fairness check
│   └── results.py          # saves each run's report to disk
├── results/                # created automatically -- one file per run (not tracked in git)
├── results_multiclass/     # week 9: same, for the 3-class runs (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 6–7 | Boosting & probability-based metrics | `gradient_boosting`, `hist_gradient_boosting` and `naive_bayes` added to `src/model.py`; evaluation rewritten to score out-of-fold **probabilities** on eight metrics with `roc_auc` as the selection metric (`src/evaluate.py`, `src/tuning.py`); a no-model floor (dummy) and a persistent scoreboard at `results/runs.csv` (`src/results.py`, `main.py`); `compare_models.py` fills the whole board in one run |
| 8 | XGBoost & feature selection | `xgboost` (`XGBClassifier`) added to `src/model.py`; a learned `VoteSelector` step between preprocessing and the model, `build_pipeline` now taking a selection config and a cache `memory` folder; `corrected_paired_test` added to `src/evaluate.py`; `config.yaml` gains the `xgboost` search space and a `feature_selection` section; `main.py` tunes `select__min_votes` with the model, prints the features kept, and records the selection setting on the scoreboard (`src/results.py`) |
| 9 | Beyond COMPAS — a new kind of target | `main.py` reads the config path as a command-line argument and maps string labels to integers via a new `data.target_labels` key; `config_multiclass.yaml` added for the 3-class `score_text` target (one-hot encoding, `roc_auc_ovr`, macro metrics, output to `results_multiclass/`); `src/evaluate.py`, `src/tuning.py` and `src/model.py` made class-count-agnostic (full probability matrix, `argmax` confusion matrix, top-class fairness FPR, multiclass-safe L1 selector with the `saga` solver) — every change branches on the number of classes so the binary run stays byte-identical |
| 10 | Missing data, imputation & deployment | `src/preprocessing.py` gains a `_NUMERIC_IMPUTERS` registry (`median`, `mean`, `knn`, `iterative`/MICE, `random_forest`/missForest) and `build_preprocessor()` now **scales numeric columns before imputing**, so distance- and model-based imputers compare columns on one scale; `config.yaml` / `config_multiclass.yaml` gain `imputation` options and `output.model_path`; the chosen imputer is printed, written to the report header (`src/results.py`) and recorded in `runs.csv`; `main.py` now **saves the final fitted pipeline** to `models/model.joblib`, and a new `predict.py` loads it to score a CSV of new people from the terminal (one row out per row in); `.gitignore` gets `models/` and `predictions.csv`. Every imputer learns from the features only, never the target, so it runs unchanged at prediction time |
| 11 | Anomaly detection | `src/preprocessing.py` gains an `AnomalyScore` transformer (Isolation Forest or LOF, fitted per fold) that appends an `anomaly_score` column; `build_pipeline()` takes `anomaly_config` and places the step after `prep`, before feature selection; `config.yaml` gains the `anomaly` section (`method: "none"` default); `main.py` passes it and records the method in `runs.csv` and the report header; `predict.py` unchanged. On COMPAS the score doesn't help — Isolation Forest is indistinguishable from none (p = 0.29), LOF is significantly worse (p = 0.022) — so it's off by default |
| 13 | Explaining the model | `src/explain.py` added — permutation importance (drop in roc_auc per shuffled column, measured per fold), SHAP (`TreeExplainer` on probabilities, read after preprocessing) and LIME (a local linear model on the original columns, with a fidelity R²), plus side-by-side ranking and per-person plots; `config.yaml` gains an `explain` section; `main.py` runs it after the scoreboard and writes both global rankings and the chosen people into the run report (images saved to `results/explain_<run>/`); `shap`, `lime` and `matplotlib` added to `requirements.txt`; `predict.py` unchanged. The two global rankings agree at the top (`priors_count` ≫ `age` > `age_cat` on both permutation importance and mean \|SHAP\|). *(Week 12 — time-dependent data — added nothing to the pipeline: a leakage checklist for the project only.)* |

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, loads and preprocesses the data, trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises. 
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.
