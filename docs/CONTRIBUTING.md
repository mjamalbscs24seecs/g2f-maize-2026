# How we work

## One-time setup (each member)
```bash
git clone https://github.com/mjamalbscs24seecs/g2f-maize-2026.git
cd g2f-maize-2026
pip install -e ".[dev]"     # package, its dependencies, pytest and the git hooks
nbstripout --install        # strips notebook outputs on every commit
pre-commit install          # blocks big files, formats code
pytest -q                   # fake data only; one expected failure (xfailed)
```
Colab: create a fine-grained GitHub token (Settings → Developer settings → Fine-grained tokens), repo `g2f-maize-2026` only,
permission *Contents: read and write*. Save it in Colab Secrets as `GH_TOKEN`. Never paste it into a cell.

## Every piece of work
```bash
git checkout main && git pull
git checkout -b <lane>/<initials>-<topic>     # e.g. feat/mb-weather-windows
# ... work, commit small steps ...
git pull origin main                          # fix conflicts on your branch, not on main
git push -u origin <branch>                   # then open a PR on GitHub
```
- Lanes: `setup`, `feat`, `model`, `eval`, `fix`, `docs`. Initials: `sa`, `ma`, `mb`, `mc`, `md`.
- A branch lives at most one day. PRs stay under about 300 changed lines of code.
- PR description: what changed; run folder + within-environment r 2023/2024 for model changes; anything others must rerun.
- One approval to merge. SAIF reviews shared files; A↔B and C↔D review each other. Use *Squash and merge*, delete the branch.
- Shared files (`configs/base.yaml`, `paths.py`, `splits.py`, `evaluate.py`, `config.py`) need SAIF's approval and a team-chat message.
- Never commit data, models, tokens, notebook outputs or files over 5 MB. Exception: the saved validation runs in `runs/`.
  2026 predictions and unpublished results stay out (see `.gitignore`).
- Commit messages: `<lane>: <what>`, e.g. `feat: add heat-day features for flowering window`.

## Naming
| Thing | Pattern | Example |
|---|---|---|
| Python file / function / variable | snake_case | `add_weather_windows()` |
| Class | PascalCase | `GbdtModel` |
| Notebook | `<NN>_<lane>_<topic>.ipynb` | `20_gbdt_lgbm_optuna.ipynb` |
| Column | snake_case, unit suffix | `yield_mg_ha`, `precip_mm_flowering` |
| Feature prefix | `wx_`, `soil_`, `mgmt_`, `ec_`, `geno_pc_`, `hist_` | `geno_pc_07` |
| Processed data | `features_<version>_<part>.parquet` | `features_v2_train.parquet` |
| Run folder | `<YYYYMMDD>_<model>_<desc>_<initials>` | `20261214_lgbm_optuna_t50_ma` |
| Model name | `ridge`, `xgb`, `lgbm`, `marker_ridge`, `gxe_nn`, `blend` | |
| Submission | `submission_<YYYYMMDD>_<model>.csv` | `submission_20261219_blend.csv` |

`g2f.data.load_train()` converts the data-prep column names (`Env`, `Yield_Mg_ha`, `gPC7`, ...) to this scheme.
Only `g2f.submission` converts back to `Env, Hybrid, Yield_Mg_ha`.

## Experiments
- Load data with `g2f.data.load_train(cfg)` and split with `g2f.splits` only.
- The competition metric is the mean within-environment Pearson r (higher is better); RMSE is a diagnostic.
- Seed 42. Tune on the mean r of 2023 and 2024 (tuning on one year overfits it). 2025 opens once, in Stage 5.
- Every result goes through `new_run()` + `log_run()`; `promote_if_best()` only promotes a run that raises the mean r and does not lower either year's r; tell the chat when it does.
