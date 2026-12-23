<img src="docs/assets/banner.svg" width="100%" alt="Which corn wins in a field it has never seen? Genomes to Fields 2026: maize yield prediction. Three corn plants of different heights.">

# Maize yield prediction, Genomes to Fields 2026

We predict how well corn hybrids will yield in a season the model has never seen, from their DNA and the conditions in the field. This is our team's entry to the [Genomes to Fields 2026 prediction competition](https://www.maizegxeprediction.org/about/).

**Our final model reaches r = 0.369 inside fields**, averaged over the 2023 and 2024 seasons. Our first LightGBM model reached 0.351.

Here r is the correlation between predicted and real yield, calculated inside each field and then averaged over fields. An r of 1 is a perfect match and 0 is no better than chance.

## The problem

<img src="docs/assets/problem.svg" width="100%" alt="Illustration. In one field hybrid A is tallest and C is shortest. In another field and year, C is tallest and A is last.">

The same hybrid can come first in one field and last in another, because genes and growing conditions act together. The competition asks for the yield of 8,230 hybrid and field combinations in 2026. It scores how well we order the hybrids **inside each field**, so knowing which fields are good earns nothing.

We train on 128,597 rows of Genomes to Fields data from 2014 to 2025. Each row is one hybrid in one field trial.

<img src="docs/assets/features.svg" width="100%" alt="The 320 input columns: 203 crop model, 50 DNA summary, 44 weather, 10 soil, 8 site, 4 missing-data flags and 1 genetic score.">

## How it works

<img src="docs/assets/pipeline.svg" width="100%" alt="DNA markers go into a ridge regression that gives one genetic score. The score, 50 PCA columns made from the markers, and the field conditions go into LightGBM, which gives a ranking inside each field.">

1. **Genetic score.** Ridge regression reads all 2,425 DNA markers and gives each hybrid one number: how far above or below the field average it should yield. Training rows get their score from a model that did not see their year.
2. **Yield model.** LightGBM combines that score with weather, soil, location and 50 PCA columns that summarise the markers.
3. **Tuning.** We ran 30 Optuna trials and kept the settings with the best mean r over 2023 and 2024.

LightGBM builds its trees one after another. Each new tree corrects the errors that are left:

<img src="docs/assets/boosting.gif" width="100%" alt="Animated illustration of gradient boosting. The prediction line fits the points more closely as trees are added, and the remaining errors shrink.">

## Results

<img src="docs/assets/results.svg" width="100%" alt="Mean r inside fields: XGBoost baseline 0.341, LightGBM baseline 0.351, LightGBM with genetic score, tuned, 0.369. The table below has the values for each season.">

| Model | r 2023 | r 2024 | Mean r |
|---|---:|---:|---:|
| XGBoost baseline | 0.436 | 0.245 | 0.341 |
| LightGBM baseline | 0.445 | 0.257 | 0.351 |
| **LightGBM + genetic score, tuned** | **0.448** | **0.290** | **0.369** |

We scored the 2025 holdout once and got r = 0.429. That run used an earlier 15-trial version of the settings. The final settings were not scored on 2025.

## How we tested it

<img src="docs/assets/validation.svg" width="100%" alt="Validation 1 trains on 2014 to 2022 and scores 2023. Validation 2 trains on 2014 to 2023 and scores 2024. The holdout trains on 2014 to 2024 and scores 2025 once. The submission trains on 2014 to 2025 and predicts 2026.">

Each test trains on past years and predicts a later one, as the competition does. A random split would put the same trials and weather in both training and test data, and the scores would look too good.

## Run it

The notebooks run in Google Colab. The data, models and run outputs are not in this repository. Get the competition files from the [organisers](https://www.maizegxeprediction.org/about/).

| Step | Notebook |
|---|---|
| 1. Build the training table | [`00_data_prep.ipynb`](notebooks/00_data_prep.ipynb) |
| 2. Train and tune the models | [`20_gbdt_baseline_tuning.ipynb`](notebooks/20_gbdt_baseline_tuning.ipynb) |
| 3. Train the final model and predict 2026 | [`90_final_train_predict.ipynb`](notebooks/90_final_train_predict.ipynb) |

The final settings are in [`configs/final.yaml`](configs/final.yaml), and the shared code is in [`src/g2f`](src/g2f). Team members: see [`CONTRIBUTING.md`](docs/CONTRIBUTING.md) for the Colab token, branches and naming. The [project guide](docs/PROJECT_GUIDE.md) explains the features and terms.

## Team

| Name | Role |
|---|---|
| [Muhammad Saif Jamal](https://github.com/mjamalbscs24seecs) | Team lead, final model and submission |
| [Muhammad Ibrahim](https://github.com/mibrahim2027) and Sana Ur Rehman | Genetics, model tuning and testing |
| Umer Tahir | Team member |
| Haris | Team member |

### Genetics, model tuning and testing

Muhammad Ibrahim and Sana Ur Rehman worked on how the model uses DNA, how its settings are chosen, and whether its scores can be trusted.

- **Genetics.** They compared several ways to give the model DNA information. Every version was trained on past seasons and scored on a season it had not seen.
- **Model tuning.** They searched for better LightGBM and XGBoost settings, with 30 trials for each model. The search used 2021 and 2022, and the check used 2023 and 2024, so the settings were not judged on the seasons that chose them.
- **Fair comparison.** They wrote a [comparison script](experiments/audit_eval.py) that scores each recipe season by season with the competition metric. It repeats runs with different random seeds and shows how much a result changes when the set of fields changes.
- **Leakage checks.** They [tested](tests/test_audit.py) that yields from the predicted season cannot reach the model, and that the model shows no skill when the training yields are shuffled. They also corrected the checks on scores and submission files.
