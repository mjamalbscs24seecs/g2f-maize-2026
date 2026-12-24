<img src="docs/assets/banner.svg" width="100%" alt="Which corn wins in a field it has never seen? Genomes to Fields 2026: maize yield prediction. Three corn plants of different heights.">

# Maize yield prediction, Genomes to Fields 2026

We predict how well corn hybrids will yield in a season the model has never seen, from their DNA and the conditions in the field. This is our team's entry to the [Genomes to Fields 2026 prediction competition](https://www.maizegxeprediction.org/about/).

**Our final model reaches r = 0.369 inside fields**, averaged over the 2023 and 2024 seasons. Our first LightGBM model reached 0.351. Averaging it with a DNA-only model [adds a little more](#what-we-learned), mostly in seasons full of new hybrids. A stronger DNA model adds more on average. Both steps are tested and have their own prediction files, but the final model stays as it is.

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

## What we learned

After choosing the final model, we tested more ideas on up to six seasons, 2019 to 2024. Ranges in brackets are 95% intervals over fields.

### Averaging two models helps

The best result comes from averaging two different models:

- **LightGBM with the final settings**, trained on how far each hybrid is above or below its field's average, not on the yield itself.
- **The ridge regression score**, which uses DNA only.

We put both on the same scale inside each field and take the mean. Over 160 fields, r rises by **0.007 [0.001, 0.013]** against the final model.

<img src="docs/assets/gain.svg" width="100%" alt="Change in r of the averaged model against the final model. 2019: minus 0.005, 2020: minus 0.002, 2021: plus 0.006, 2022: plus 0.023, 2023: minus 0.004, 2024: plus 0.023. 2020, 2022 and 2024 have mostly new hybrids.">

| Mean r | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | All six |
|---|---:|---:|---:|---:|---:|---:|---:|
| Final model | 0.238 | 0.093 | 0.335 | 0.352 | 0.454 | 0.285 | 0.293 |
| **Averaged with ridge** | 0.233 | 0.091 | 0.341 | **0.374** | 0.449 | **0.308** | **0.299** |

These runs average three random seeds, so 2023 and 2024 differ slightly from the results table above. The 2019 and 2020 runs use a table that we rebuilt from public data. The other seasons use the official competition table.

The gain comes mostly from 2022 and 2024. In 2019, 2020 and 2023, r falls slightly. Giving LightGBM 70% of the weight and ridge 30% works about as well or slightly better: +0.009 [0.005, 0.014], with the weight for each season chosen on the other five.

### A stronger DNA model helps more, but not in every season

Ridge regression gives every marker its own effect and adds them up. A second DNA model, [`gxe.py`](src/g2f/models/gxe.py), also compares whole DNA patterns, so it can learn that some genes work well only together. It separates what a hybrid does everywhere from what it does in one state, season or field.

We tested it on ten seasons of the official table. 2019 to 2024 are predicted from earlier seasons only. 2014 to 2017 have too little history for that, so there we train on all other seasons, also later ones, and remove hybrids until only about 20% are known, as in 2026. The mixing weight of each season was chosen on the other nine.

| Mean r over fields | 2019 to 2024 | 2020, 2022, 2024: mostly new hybrids | 2014 to 2017, made to look like 2026 |
|---|---:|---:|---:|
| Final model | 0.294 | 0.247 | 0.353 |
| 70% LightGBM, 30% ridge | 0.304 | 0.263 | 0.359 |
| **LightGBM with the stronger DNA model** | **0.322** | **0.292** | **0.375** |

Against the 70/30 blend it gains 0.018 [0.013, 0.023] over 2019 to 2024. It still failed a rule that we had fixed before the test: no season may lose more than 0.005 against that blend. Nine seasons gained, but 2014 changed by −0.0075 [−0.029, 0.010]. With 24 fields that can be chance, so we kept the model as an extra entry and report the failed rule. We chose its design after seeing 2020 and 2022, so the gain in a new season may be smaller.

### New hybrids are the hard part

The final model reaches r = 0.43 for hybrids it has seen in earlier seasons. For new hybrids it reaches 0.24 if both parents are known, and 0.13 otherwise. Only 18% of the 2026 rows are hybrids that were grown between 2014 and 2024, so this matters for the competition. In 2020, 2022 and 2024, when most hybrids were new, averaging adds 0.015 [0.006, 0.024].

### What else we tried

| Idea | Change in r | Seasons | Result |
|---|---:|---|---|
| Add the genetic score to the first LightGBM model | +0.030 [0.016, 0.044] | 2020 to 2022 | Helps, in the final model |
| Train on yield minus the field average, without the ridge average | +0.001 [−0.006, 0.007] | 2023, 2024 | No clear gain |
| Tune LightGBM again, on 2021 and 2022 | −0.005 [−0.012, 0.001] | 2023, 2024 | No gain |
| Tune XGBoost the same way | +0.011 [0.003, 0.020] | 2023, 2024 | Better than before, but not ahead of LightGBM |
| Keep 20 DNA summary columns, not 50 | −0.019 [−0.032, −0.006] | 2023, 2024 | Worse |
| Add the average yield of each parent | −0.003 [−0.008, 0.001] | 2023, 2024 | No gain |
| Add a drought index (SPEI) | −0.002 [−0.005, 0.000] | 2019 to 2022 | No gain |

Each row compares a model with the same model without the change. The first and last rows use the table rebuilt from public data.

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

| Name | Work |
|---|---|
| [Muhammad Saif Jamal](https://github.com/mjamalbscs24seecs) | Team lead, final model and submission |
| [Muhammad Ibrahim](https://github.com/mibrahim2027) and Sana Ur Rehman | **Genetics:** compared ways to give the model DNA information, always scored on an unseen season<br>**Model tuning:** 30 trials each for LightGBM and XGBoost, chosen on 2021 and 2022, checked on 2023 and 2024<br>**Averaging:** LightGBM and ridge combined, tested on six seasons and built as a [70/30 blend](src/g2f/blend.py)<br>**Environment:** measured what weather, soil and crop model data add, and tested a drought index<br>**Fair comparison:** a [script](experiments/audit_eval.py) that scores each recipe by season, with repeated seeds and different sets of fields<br>**Leakage checks:** [tests](tests/test_audit.py) that future yields cannot reach the model and that shuffled yields give no skill<br>**Pipeline fixes:** bugs in run selection, the submission check and the install, and the update to the new 2026 template<br>**2026 predictions:** trained the final recipe and the blend on 2014 to 2025 and checked both files against the template<br>**Research and presentation:** [literature review](docs/literature_review.md), [explainer video](https://github.com/mjamalbscs24seecs/g2f-maize-2026/releases/tag/explainer-video) and this page |
| Umer Tahir | Team member |
| Abbas Raza Zaidi | Team member |
