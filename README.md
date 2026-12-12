# G2F 2026 maize yield prediction

Team code for the Genomes to Fields 2026 competition: predict `Yield_Mg_ha` for 9,489 (Env, Hybrid) pairs in 2026.
Code lives here; **data, models and run outputs live on Google Drive** in `MyDrive/G2F_project/`.

## Quick start (Colab)
1. Add your GitHub token to Colab Secrets as `GH_TOKEN` (key icon, left sidebar). See `docs/CONTRIBUTING.md`.
2. Open a notebook from `notebooks/` in Colab (File → Open notebook → GitHub tab), set `OWNER` and `BRANCH` in the first cell, then *Run all*.
3. Every run lands in `G2F_project/runs/<YYYYMMDD>_<model>_<desc>_<owner>/` and in `runs/results_log.csv`.

## Splits and metric (same for everyone)
| Part | Years | Use |
|---|---|---|
| fit | all years before the validation year | training |
| validation | 2023, 2024 | compare and tune models on the mean RMSE of both years |
| holdout | 2025 | sealed until 18 Dec; the code refuses it until `holdout_open: true` |
| test | 2026 | submission |

Metric: RMSE in Mg/ha per validation year plus their mean (`rmse_val_mean`), and mean within-site Pearson r.

## Layout
```
configs/      base.yaml (shared constants) + one yaml per model setting
src/g2f/      paths, config, data, splits, evaluate, results_log, submission, features/, models/
notebooks/    00 data prep · 10 features (B) · 20 gbdt (A) · 30 genomic (C) · 40 eval/blend (D) · 90 final (SAIF)
tests/        pytest smoke test on fake data
scratch/<initials>/   personal sandbox, never imported
docs/         CONTRIBUTING.md (rules), competition_rules.md, feature_changelog.md
```

## Owners
| Area | Owner |
|---|---|
| `paths.py`, `config.py`, `splits.py`, `configs/base.yaml`, notebooks 00 and 90 | SAIF |
| `models/gbdt.py`, notebooks 20_* | Member A |
| `features/`, notebooks 10_* | Member B |
| `models/genomic.py`, notebooks 30_* | Member C |
| `evaluate.py`, `results_log.py`, `submission.py`, notebooks 40_*, `reports/` | Member D |

## Status
| Model | RMSE 2023 | RMSE 2024 |
|---|---|---|
| Training mean | 3.28 | 3.28 |
| Ridge | 2.98 | 3.16 |
| XGBoost (untuned) | 2.52 | 2.83 |

The live numbers are in `G2F_project/runs/results_log.csv`.
