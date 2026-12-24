# Stage 5 hand-off: blend and final recipe, 2026-12-24

Prepared by Muhammad Ibrahim. Saif has not reviewed the change to notebook 90 yet.

## What changed
- New: `src/g2f/blend.py` (`RidgeBlend` and `make_model`), `configs/final_blend.yaml`, `notebooks/40_eval_blend.ipynb`, `docs/competition_rules.md`, `tests/test_blend.py`.
- Notebook 90: `CONFIG` picks `final` or `final_blend`. `SCORE_HOLDOUT` is `False`, so 2025 is not scored again by accident. With `final` the recipe is the same as before.
- `configs/final.yaml` is unchanged.

## The blend
70% LightGBM trained on yield minus the field average (mean of seeds 42, 7 and 2026) and 30% marker ridge score. Both are standardised inside each field before they are added.

## Results
Official table, trained on the years before the scored one.

| Recipe | r 2023 | r 2024 | Mean r |
|---|---|---|---|
| `final` (one seed) | 0.4506 | 0.2824 | 0.3665 |
| `final_blend` | 0.4537 | 0.3037 | 0.3787 |

- Difference: +0.012 (95% interval 0.003 to 0.021, 52 fields). Part of it comes from averaging three seeds.
- Over 2019 to 2024, with three seeds for both recipes, the gain is +0.010 (0.005 to 0.014, 160 fields). It is +0.009 (0.005 to 0.014) when the weight of each season is chosen on the other five. 2019 and 2020 use a table rebuilt from public data.
- The best weight on 2023 alone is 0.2, which gives r 0.299 in 2024. The weight 0.3 comes from the six-season test.

## 2025 holdout
Scored once by the team: r 0.429 with the earlier 15-trial settings of LightGBM. The blend was not scored on 2025.

## Submission files
- `submission_20261223_lgbm.csv`: recipe `final`.
- `submission_20261224_blend.csv`: recipe `final_blend`, trained on 2014 to 2025. `check_submission` passes with the current template (8,230 rows, 23 fields).
- Both are on Ibrahim's computer, not in the repository. Neither has been uploaded.

## What the next member must know
- Most of the gain comes from 2022 and 2024. 2020 and 2023 show almost none.
- The LightGBM settings were tuned on 2023 and 2024, so those scores are a little too good.
- Average yields per field differ between the two files, for example 5.2 and 10.4 Mg/ha at SDH2. The blend takes the field level from past yields of the same site or state. The competition score ignores the field level. Do not use the file as a yield forecast.
- To run notebook 90 for the blend, set `CONFIG = "final_blend"`.
