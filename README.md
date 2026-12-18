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
| validation | 2023, 2024 | compare and tune models on the mean within-environment r of both years |
| holdout | 2025 | sealed until 18 Dec; the code refuses it until `holdout_open: true` |
| test | 2026 | submission |

Metric (official, EvalAI challenge 2742): Pearson r between predicted and true yield **within each environment**, averaged over environments (`r_val_mean` = mean of 2023 and 2024; higher is better). RMSE is a diagnostic. Only 5 EvalAI submissions are allowed in total.

## Layout
```
configs/      base.yaml (shared constants) + one yaml per model setting
src/g2f/      paths, config, data, splits, evaluate, results_log, submission, features/, models/
notebooks/    00 data prep · 10 features · 20 gbdt · 30 genomic · 40 eval/blend · 90 final
tests/        pytest smoke test on fake data
scratch/<initials>/   personal sandbox, never imported
docs/         IMPLEMENTATION_PLAN.md, PROJECT_GUIDE.md, CONTRIBUTING.md, handoff/, feature_changelog.md
```

## Owners and stages
Work passes from member to member; see `docs/IMPLEMENTATION_PLAN.md` (start there) and `docs/PROJECT_GUIDE.md`.

| Stage | Member (initials) | Area |
|---|---|---|
| 1 and 6 | SAIF (`sa`), lead and submitter | `paths.py`, `config.py`, `splits.py`, `configs/base.yaml`, notebooks 00 and 90, final submission |
| 2 | Member 2 (`ma`) | genetics: `models/genomic.py`, notebooks 30_* |
| 3 | Member 3 (`mb`) | environment features and G×E: `features/`, notebooks 10_* |
| 4 | Member 4 (`mc`) | `models/gbdt.py`, notebooks 20_* |
| 5 | Member 5 (`md`) | `evaluate.py`, `results_log.py`, `submission.py`, notebooks 40_*, `configs/final.yaml` |

## Status
| Model | r 2023 | r 2024 | r mean | RMSE 2023 | RMSE 2024 |
|---|---|---|---|---|---|
| LightGBM baseline | 0.445 | 0.257 | 0.351 | 2.495 | 2.819 |
| XGBoost baseline | 0.436 | 0.245 | 0.341 | 2.519 | 2.849 |
| Ridge | | | | 2.98 | 3.16 |

The live numbers are in `G2F_project/runs/results_log.csv`.
