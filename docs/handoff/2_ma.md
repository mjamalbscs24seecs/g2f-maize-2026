# Stage 2 hand-off: Muhammad Ibrahim (ma), 2026-12-24

## What I changed
- PRs merged: none yet. Branch `feat/ma-genetics`, based on `main` after PR #4.
- New files / modules: `src/g2f/features/parents.py` (parent effects, built inside each split), `experiments/stage2_genetics.py` (six recipes, four years, three seeds), three test files.
- Changed: `src/g2f/models/gbdt.py` can train on yield minus the field mean and still predicts Mg/ha. `src/g2f/features/genetic.py` and `src/g2f/data.py` accept a limit on the number of genetic PCs.
- Config changes: new `configs/lgbm_centred.yaml`. All new options are off by default, so existing configs give the same predictions as before. `feature_version` is unchanged.

## Results
All features, predictions averaged over seeds 42, 7 and 2026. The recipe was chosen on 2021 and 2022, then checked on 2023 and 2024. 2025 was not scored.

| Run | Model | RMSE 2023 | RMSE 2024 | r 2023 | r 2024 | Mean r |
|---|---|---|---|---|---|---|
| Team recipe (absolute yield, 50 PCs) | LightGBM | 2.505 | 2.751 | 0.4535 | 0.2852 | 0.3694 |
| **Field-centred target, 50 PCs (chosen)** | LightGBM | 2.449 | 2.935 | 0.4532 | 0.2868 | 0.3700 |
| Centred, 20 PCs | LightGBM | 2.476 | 2.957 | 0.4474 | 0.2545 | 0.3510 |
| Centred, 10 PCs | LightGBM | 2.493 | 2.907 | 0.4430 | 0.3055 | 0.3742 |
| Centred, no PCs | LightGBM | 2.638 | 2.846 | 0.3901 | 0.2674 | 0.3288 |
| Centred, 50 PCs, parent effects | LightGBM | 2.490 | 2.911 | 0.4523 | 0.2813 | 0.3668 |

The chosen recipe differs from the team recipe by +0.0006, with a 95% interval of -0.006 to +0.007 over 52 fields. That is no gain. Do not replace `configs/final.yaml` with it.

## Tried, did not help
- Centred target with all features: see above. Without weather and soil the same change gives +0.027 (0.007 to 0.049). A likely reason is that those features already tell the model how good each field is.
- Fewer PCs. Ten PCs have the highest mean r, but they lose 0.010 in 2023, which breaks the promotion rule, and they were fourth on the years used for choosing.
- Parent effects: -0.003 (-0.008 to 0.001) against the centred model with all features, and -0.011 (-0.018 to -0.004) without weather and soil.

## What the next member must know
- Parent effects are missing in 37 to 75% of the training rows, because the year groups used to build them are wide. The test above is therefore a weak test of the idea.
- The LightGBM settings were tuned earlier on 2023 and 2024 with absolute yield. The check years are the same, so this comparison favours the team recipe a little.
- Without weather and soil, the rule chose 20 PCs, and that choice failed the check. The 50-PC result there is a reference that was set in advance, not the chosen recipe.
- The centred model is still useful as one part of an average with the marker ridge score. See the Stage 4 hand-off.
- One seed can move the r of a year by up to 0.04. Compare averages over seeds.
- If you add a target column to the feature table, exclude it yourself: `feature_columns` leaves out the yield by its fixed name only.
