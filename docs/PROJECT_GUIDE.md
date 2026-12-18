# Understanding the G2F 2026 maize project

A plain-language guide for every team member: what we predict, what the data is, how we test, what the models do, what has been run so far, and how the code and GitHub workflow fit together. Read this before your stage in `docs/IMPLEMENTATION_PLAN.md`.

---

## 1. The problem

For every pair of (field trial, maize hybrid) in 2026 we predict the grain yield in **Mg/ha** (tonnes per hectare), for example 10.4. The competition gives a template of **9,489** pairs and we return it with a `Yield_Mg_ha` column filled in.

This is **regression** (predicting a number), not classification (predicting a label).

### How the competition scores us (official rules, checked 15 Dec 2026)

The winner has the **highest average within-environment Pearson r**: for each 2026 environment, the organisers compute the Pearson correlation between our predicted yields and the true yields of its hybrids, then average those r values over environments. So:

- Only the **ranking and spread of hybrids inside each field** matters. If we predicted every yield in a field 2 Mg/ha too high, the score would not change.
- RMSE is not used for ranking. We still report it as a sanity check, because the file must contain realistic absolute yields (Mg/ha at 15.5% moisture).
- Only **5 successful submissions** are allowed for the whole competition (15 Dec 2026 to 15 Jan 2027); the best one counts. Files must keep the template headers, have all 9,489 rows, no missing values, and be uploaded as **Public**.
- Every team member had to register on the organisers' form by 14 Dec 2026.

Sources: `COMPETITION_DATA_README.docx`, [maizegxeprediction.org/about](https://www.maizegxeprediction.org/about/), [EvalAI challenge 2742](https://eval.ai/web/challenges/challenge-page/2742/evaluation).

| | Classification | Regression (our project) |
|---|---|---|
| Output | A label: spam / not spam | A number: 9.82 Mg/ha |
| A prediction is... | right or wrong | close or far |
| Metrics | accuracy, precision, recall, F1 | RMSE, MAE, R², correlation |

Precision and recall need a yes/no answer per row, so they do not apply. A prediction of 9.6 when the truth is 10.0 is not "wrong", it is 0.4 Mg/ha off. For numbers we use correlation (does the model order hybrids correctly?) and RMSE (how far off are the numbers?).

---

## 2. The data: from raw files to one table

The data prep notebook (`notebooks/00_data_prep.ipynb`) turned 11 raw files into one table: **128,597 rows × 328 columns** (about 0.34 GB in memory), saved on Drive in `G2F_project/processed/`.

- **Env** = one field trial in one year, e.g. `IAH1_2023` (site IAH1, Iowa, 2023).
- **Hybrid** = one maize variety named by its two parents, e.g. `B73/PHN82`.
- **One row** = this hybrid, grown in this trial, yielded this much.
- **Target:** each hybrid is planted in 2+ plots per trial; the plots are averaged. About 203,000 plots became 128,597 rows. Blank yields were dropped (blank = not measured, not zero).

### The 319 input features (version v1)

| Group | Count | Examples | Meaning |
|---|---|---|---|
| Site and management | 4 (+4 categorical) | `lat`, `lon`, `irrigated`, `plant_doy`; `site`, `state`, `treatment`, `prev_crop` | Where and how the trial was grown |
| Soil | 10 | `soil_ph`, `soil_om`, `soil_nitrate`, `soil_clay` | Soil tests (missing for some sites) |
| Weather | 44 | `wx0_29_tmean`, `wx60_89_rain`, `wx60_89_hot_days` | 11 summaries × 4 windows of 30 days after planting |
| Environmental covariates | 203 | `ec_tt_emeenj` | Crop-model variables per growth stage, from the competition |
| Genetics | 50 | `geno_pc_01` ... `geno_pc_50` | 2,425 DNA markers compressed with PCA |
| Missing-data flags | 4 | `has_soil`, `has_weather`, `has_ec`, `has_geno` | Whether a source was missing |

How they were chosen: by crop knowledge plus one hard rule, **every feature must exist for 2026** (anything missing from the test files was dropped). Left out on purpose: IDs, the yield itself, raw dates, raw daily weather (summarised into windows), and the 11 GB dense marker file. Weather is split into windows because timing matters: heat around flowering (days 60-89 after planting) hurts yield far more than heat in the first month.

**PCA** is used for genetics (2,425 markers → 50 PCs). It is *not* used on weather or soil for the tree models, because trees handle correlated features and raw features stay explainable.

Genetic features are Stage 2 of the plan; data-driven selection of environment features (importance, ablation, new features) is Stage 3.

**Weather caveat:** in the 2026 test weather file, `ALLSKY_SFC_PAR_TOT` and `ALLSKY_SFC_SW_DNI` stop on 30 Aug 2026, so they must not be used (we do not). The other columns run to early November.

---

## 3. Honest testing: split by year

We test the way the competition tests us: train on past years, predict a year the model has never seen. A random split would leak the same trials and weather into training and testing.

| To score | Train on | Rows trained | Rows scored |
|---|---|---|---|
| 2023 (validation) | 2014-2022 | 96,326 | 11,615 |
| 2024 (validation) | 2014-2023 | 107,941 | 9,962 |
| 2025 (holdout, sealed) | 2014-2024 | 117,903 | 10,694 |
| 2026 (submission) | 2014-2025 | 128,597 | 9,489 (answers hidden) |

- **Validation (2023, 2024):** where we compare and tune models. Two years, because one season can be lucky. 2024 is the harder year.
- **Holdout (2025):** locked in the code (`g2f.splits`) until 19 Dec, opened once for a final honest check.
- **Test (2026):** the competition keeps the true yields.

---

## 4. The two metrics

### Within-environment Pearson r (the competition metric, higher is better)

Inside each environment, compute the Pearson correlation between predicted and true yields of its hybrids, then average over environments (−1 to 1; 1 = hybrids perfectly ordered in every field). Our code reports it per year as `r_within_site_2023`, `r_within_site_2024`, and their mean `r_val_mean`, which is what we rank runs by, tune on, and use in `promote_if_best()`.

Why it is hard for us now: our models score r ≈ 0.44 in 2023 but only ≈ 0.25 in 2024. They are good at telling which *fields* yield more (that helps RMSE) but weak at ordering *hybrids within a field*, which is exactly what the competition measures. Features that are identical for every hybrid in a field (that field's soil and weather) cannot change the order inside it by themselves; only genetics and gene × environment interactions can. That is why genetics is Stage 2.

### RMSE (diagnostic)

Square each row's error, average the squares, take the square root:

```
RMSE = sqrt( mean( (prediction - true)^2 ) )
```

| Row | True | Predicted | Error | Error² |
|---|---|---|---|---|
| 1 | 10.0 | 9.0 | -1.0 | 1.00 |
| 2 | 8.0 | 8.5 | +0.5 | 0.25 |
| 3 | 12.0 | 9.0 | -3.0 | 9.00 |

Mean of squares = 3.42 → RMSE = 1.85 Mg/ha. Same unit as yield; lower is better. Predicting the training average gives 3.28. We keep it to make sure the submitted yields are realistic, but it does not decide anything.

---

## 5. The models

- **Training mean:** same number for every row. RMSE 3.28. The floor.
- **Ridge regression:** one weight per feature (yield = w1 × rain + w2 × heat + ... + b) with a penalty that keeps weights small. Only straight-line relationships. RMSE 2.98 / 3.16. The 203 EC features break it (too correlated), so ridge leaves them out.
- **Decision tree:** a learned flowchart of yes/no questions:
  ```
  irrigated = 0 ?
  ├─ yes → wx60_89_hot_days > 6 ?
  │         ├─ yes → 7.1
  │         └─ no  → 9.8
  └─ no  → 11.2
  ```
- **Gradient boosting:** hundreds or thousands of small trees in sequence; each new tree fixes the errors left by the previous ones; the prediction is their sum, each scaled by the *learning rate*.
- **XGBoost** (GPU, about 25 s per fit) and **LightGBM** (CPU, 2.5-4.5 min per fit on Colab) are two libraries for gradient boosting.

| Setting | Meaning | Larger means |
|---|---|---|
| `n_estimators` | number of trees | more capacity, slower |
| `learning_rate` | weight of each tree | faster learning, more overfitting risk |
| `num_leaves` / `max_depth` | size of each tree | more complex interactions |
| `min_child_samples` / `min_child_weight` | minimum data in a leaf | smoother, less overfitting |
| `subsample` | share of rows per tree | below 1 adds randomness |
| `colsample_bytree` | share of features per tree | below 1 stops a few features dominating |
| `reg_lambda`, `reg_alpha` | penalties | more conservative |

---

## 6. What has been run so far (as of 12 Dec)

All runs used feature version v1 and notebook `20_gbdt_baseline_tuning.ipynb`. Sorted by the competition metric.

| Run | Model | r 2023 | r 2024 | **r mean** | RMSE 2023 | RMSE 2024 |
|---|---|---|---|---|---|---|
| `20261212_lgbm_baseline_sa` | LightGBM | **0.445** | **0.257** | **0.351** | 2.495 | 2.819 |
| `20261212_xgb_baseline_sa` | XGBoost | 0.436 | 0.245 | 0.341 | 2.519 | 2.849 |
| `20261212_lgbm_optuna_t50_sa` | LightGBM tuned on 2023 RMSE | 0.443 | 0.213 | 0.328 | **2.414** | 2.875 |
| (data prep notebook) | Ridge | | | | 2.98 | 3.16 |
| (data prep notebook) | Training mean | | | | 3.28 | 3.28 |

The live leaderboard is always `G2F_project/runs/results_log.csv`, sorted by `r_val_mean`.

### Lessons so far

1. **Tuning on one year overfits it.** Optuna scored on 2023 only found settings that improved 2023 RMSE (2.495 → 2.414) but made 2024 worse, and they lowered r in both years. Tuning now scores both years.
2. **We were optimising the wrong metric.** The first plan used RMSE; the official rules (checked 15 Dec) score within-environment r. The code now ranks runs, tunes (Optuna *maximises* mean r) and promotes the best run by `r_val_mean`. On r, the untuned LightGBM baseline is still our best model.
3. Tuning moved the numbers only a little. The bigger gains should come from genetics (Stage 2) and gene × environment features (Stage 3).

---

## 7. The code (`src/g2f/`) and the results log

All logic lives in the package; notebooks only call it. Everyone loads, splits and scores data the same way.

| File | What it does |
|---|---|
| `paths.py` | Every Drive path (`P.processed`, `P.runs`, `P.best`...). Set `G2F_ROOT` if your Drive path differs. |
| `config.py` + `configs/*.yaml` | Settings: `base.yaml` (seed 42, split years, target, feature version, `holdout_open`) merged with one model file |
| `data.py` | Loads the parquet files and renames columns to team style |
| `splits.py` | `validation_split`, `holdout_split` (locked), `final_fit_rows` (locked) |
| `evaluate.py` | Within-environment r (competition metric) and RMSE |
| `results_log.py` | `new_run`, `log_run`, `leaderboard` (sorted by `r_val_mean`), `promote_if_best` (needs higher mean r, neither year lower) |
| `submission.py` | Writes and checks the 9,489-row CSV |
| `models/gbdt.py` | XGBoost / LightGBM (`GbdtModel`, `validate`, `tune` maximising mean within-environment r) |
| `features/` | New feature modules (Stage 3) |

A run folder on Drive, e.g. `runs/20261212_lgbm_baseline_sa/`, contains `config.yaml` (exact settings), `metrics.json` (scores, git commit, notes) and `pred_val.parquet` (all 2023/2024 predictions, used for blending). `runs/results_log.csv` is rebuilt from all `metrics.json` files, so nobody overwrites anyone. `runs/best/` is a copy of the current best run. `runs/optuna_*.db` stores tuning trials so a study resumes after a disconnect.

---

## 8. GitHub workflow (why it exists and how to use it)

Last project, people worked for days on their own copies with different naming, and merging into `main` was painful. Three things prevent that now:

- **One naming scheme**, enforced by shared code (`data.py` renames columns) and the rules in `docs/CONTRIBUTING.md`.
- **Separate files per person**, so two people rarely edit the same lines (Git only conflicts on the same lines).
- **Short branches merged the same day**, through pull requests. `main` is protected by a ruleset: no direct pushes, no force pushes. Required approvals are set to 0, so you can merge your own PR.

```
git checkout main && git pull
git checkout -b feat/ma-weather-windows      # <lane>/<initials>-<topic>
# work, commit small steps
git pull origin main                         # fix conflicts on your branch
git push -u origin feat/ma-weather-windows   # open the link, Create pull request, Squash and merge, delete branch
```

**Colab and GitHub:** opening a notebook from GitHub gives you a snapshot. The first cell runs `git pull`, so the shared code is always current; restart the runtime to load new code. Colab cannot save back to `main` (you will see "Failed to save notebook"); that is expected. Use *File → Save a copy in Drive* to keep outputs. Code changes go through a branch and PR from your PC.

**Tokens:** Colab needs a GitHub token (`GH_TOKEN` in Colab Secrets) to clone the repo. Never paste it into a cell or chat.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| Env | One field trial in one year, e.g. `IAH1_2023` |
| Hybrid | One maize variety, `parent1/parent2` |
| Mg/ha | Tonnes of grain per hectare |
| Feature | An input column (rain, soil pH, a genetic PC) |
| Target | The column we predict, `yield_mg_ha` |
| Regression | Predicting a number |
| Within-environment r | Correlation of predicted vs true yields inside one field-year, averaged over fields: the competition score |
| Validation year | Held out to compare and tune models (2023, 2024) |
| Holdout | Sealed until the end for one honest check (2025) |
| Overfitting | Fitting the data you tuned on so closely that new data scores worse |
| Leakage | A feature that secretly uses information from the year being predicted |
| Hyperparameter | A setting chosen before training (trees, leaves) |
| Optuna | Library that searches hyperparameters automatically |
| PCA | Compresses many correlated columns into a few summary columns |
| G × E | Gene by environment: a hybrid that wins in one field can lose in another |
| Run | One logged experiment with its own folder on Drive |
| PR | Pull request: a proposed change shown line by line before it enters `main` |
