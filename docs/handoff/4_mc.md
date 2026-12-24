# Stage 4 hand-off: Sana Ur Rehman (mc), 2026-12-24

Prepared by Muhammad Ibrahim. Sana has not reviewed it yet.

## What changed
- PRs merged: none yet. Branch `model/mc-tuning`, based on `main` after PR #4. It shares the centred-target commit with `feat/ma-genetics`.
- New files / modules: `src/g2f/seed_average.py` (`SeedAverage`, the mean prediction over several seeds), `experiments/stage4_tuning.py` (tune, confirm, report), notebook 20 section 8, two test files.
- Config changes: new `configs/lgbm_centred.yaml`. No tuned config was added, because no tuned model beats the untuned centred LightGBM. `feature_version` is unchanged.

## Results
All features, 30 trials per model. Tuned on 2021 and 2022, checked on 2023 and 2024, predictions averaged over seeds 42, 7 and 2026. 2025 was not scored.

| Run | Model | RMSE 2023 | RMSE 2024 | r 2023 | r 2024 | Mean r |
|---|---|---|---|---|---|---|
| Team recipe (absolute yield) | LightGBM | 2.505 | 2.751 | 0.4535 | 0.2852 | 0.3694 |
| Centred, not tuned (reference) | LightGBM | 2.449 | 2.935 | 0.4532 | 0.2868 | 0.3700 |
| Centred, tuned | LightGBM | 2.473 | 2.892 | 0.4465 | 0.2834 | 0.3649 |
| Centred, not tuned | XGBoost | 2.473 | 2.888 | 0.4348 | 0.2748 | 0.3548 |
| Centred, tuned | XGBoost | 2.489 | 2.878 | 0.4491 | 0.2832 | 0.3661 |
| Marker ridge score alone | Ridge | - | - | 0.4216 | 0.2909 | 0.3563 |

The ridge score is not on the yield scale, so it has no RMSE.

Differences in r with 95% intervals over 52 fields:

| Comparison | Difference | Promotion rule |
|---|---|---|
| Tuned LightGBM against the reference | -0.005 (-0.012 to 0.001) | Fails |
| Tuned XGBoost against the reference | -0.004 (-0.010 to 0.002) | Fails |
| Tuned XGBoost against untuned XGBoost | +0.011 (0.003 to 0.020) | Passes |

## Tried, did not help
- Tuning LightGBM again. The earlier settings already do as well on years the new tuning did not see.
- Tuning XGBoost helps XGBoost, but only until it is level with LightGBM.

## What the next member must know
- **The one combination worth using:** put the centred LightGBM and the marker ridge score on the same scale inside each field (subtract the mean, divide by the standard deviation) and add them. Against the team recipe this gives +0.007 (0.001 to 0.013) over 2019 to 2024, 160 fields. On 2023 and 2024 alone, mean r is 0.379 against 0.369, a gain of +0.009 (-0.001 to 0.019).
- That gain comes mostly from 2022 and 2024 (+0.023 each). In the other four years it lies between -0.005 and +0.006. Treat it as small and uncertain.
- The scores of 2019 and 2020 use a table rebuilt from public data, because there are no runs on the official table for those years. 2021 to 2024 use the official table.
- 2020, 2022 and 2024 are seasons with mostly new hybrids, like 2026. There the average gains +0.015 (0.006 to 0.024) over the team recipe. In 2019, 2021 and 2023 it gains nothing: -0.001 (-0.009 to 0.007). This split was made after the scores were known.
- The averaged score only ranks hybrids. Before a submission, put it back on the Mg/ha scale of each field: `check_submission` rejects negative values.
- Notebook 90 trains `GbdtModel`, which ignores `seeds`. It needs `SeedAverage` in both training cells if the submitted recipe averages seeds. The owner of notebook 90 must make that change.
- The untuned settings were chosen earlier on 2023 and 2024, so the check favours them over the newly tuned ones.
- Hybrids without markers get the field mean as their ridge score.
- Use a new output folder for each feature table. The script does not record which table it used.
