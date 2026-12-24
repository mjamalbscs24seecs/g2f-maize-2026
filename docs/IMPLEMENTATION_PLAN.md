# G2F 2026 maize yield: implementation plan (5 members, one after another)

**Deadline:** Sun 20 Dec 2026 · **Lead and submitter:** Member 1 (SAIF) · **Repo:** https://github.com/mjamalbscs24seecs/g2f-maize-2026
**Data and runs:** Google Drive `MyDrive/G2F_project/` (shared folder) · **Read first:** `docs/PROJECT_GUIDE.md`

**Team (from the proposal):** Muhammad Saif Jamal (Member 1), Muhammad Ibrahim, Umer Tahir, Sana Ur Rehman, Abbas Raza Zaidi. Member 2: Ibrahim. Member 3: Abbas. Member 4: Sana. Member 5: Umer.

## Competition facts this plan follows (checked 15 Dec 2026)

Sources: `COMPETITION_DATA_README.docx`, [maizegxeprediction.org/about](https://www.maizegxeprediction.org/about/), [EvalAI challenge 2742](https://eval.ai/web/challenges/challenge-page/2742/evaluation).

| Rule | What it means for us |
|---|---|
| **Score = mean within-environment Pearson r.** r between our predictions and the true 2026 yields is computed inside each environment, then averaged over environments. Highest wins. | This is our main metric. Each environment's average yield does not matter at all; only how well we **rank hybrids inside each field**. RMSE is a diagnostic only. |
| **Only 5 successful submissions in total**, for the whole competition. The best-scoring one counts. Rejected (badly formatted) files do not use up an attempt. | Plan each upload (Part 4). Only SAIF uploads. |
| Submission = the template CSV, headers unchanged (`Env, Hybrid, Yield_Mg_ha`), all 8,230 rows, no missing values, absolute yield in Mg/ha at 15.5% moisture. Use **Upload file**, visibility **Public** (Private is grounds for disqualification). | `g2f.submission.make_submission` checks the format. |
| Submission window: 15 Dec 2026 to 15 Jan 2027 (US Central time). | Our course deadline stays 20 Dec; the remaining attempts can be used until 15 Jan. |
| **Registration: every team member had to fill in the Step One form by 14 Dec**, and the team leader creates the EvalAI team with the same team name. Unregistered teams' submissions are not considered. | Stage 1 checks this first. |
| Any model is allowed. Extra data is allowed only if it was public and free before 1 Feb 2026. | Do not pull in newer outside data. |
| To win the prize, code must be shareable and reproducible on request. | Our repo already is; keep it clean. |
| Organisers may drop failed environments or hybrids before scoring. | Nothing to do. |
| In the 2026 weather file, `ALLSKY_SFC_PAR_TOT` and `ALLSKY_SFC_SW_DNI` stop on 30 Aug 2026. | Never use those two columns (we do not). |

---

The work passes from member to member like a relay. Each member owns one stage, finishes it, merges it into `main`, writes a short hand-off note, and the next member starts from that. The baton is always **the current `main` branch plus `runs/best/` on Drive**.

| # | Member | Stage | Day | Hands over |
|---|---|---|---|---|
| 1 | SAIF (`sa`) | Registration check, setup, tuning for r, first EvalAI upload | Tue 15 Dec | Tuned baseline in `runs/best/`, everyone set up |
| 2 | Ibrahim (`ma`) | Genetics: genetic value, parent effects, env-centred target | Wed 16 Dec | genetic features + best run on them |
| 3 | Abbas (`mb`) | Environment features and gene × environment interactions | Thu 17 Dec | final feature version on Drive |
| 4 | Ibrahim and Sana Ur Rehman (`mc`) | Final model tuning and seed averaging | Fri 18 Dec | 2-3 tuned candidate models with saved predictions |
| 5 | Ibrahim and Umer (`md`) | Blend, 2025 holdout check, final recipe, submission dry run | Sat 19 Dec | `configs/final.yaml` + a checked test CSV |
| 1 | SAIF (`sa`) | Final retrain on 2014-2025, submit on EvalAI, tag `v1.0` | Sun 20 Dec | The submission |

Genetics comes before environment features because the competition scores ranking *within* each field: what separates hybrids in the same field is mostly their genetics and how they respond to that field's conditions.

While a member waits for their turn, they only do the one-time setup (Part 1) and read their stage below. They never start editing shared code early, because the previous stage changes it.

---

## Part 1. Setup prompt (every member pastes this into their AI assistant first)

Copy everything in the box into a new chat with your AI assistant (Claude, ChatGPT, Gemini...). Replace the two `<...>` values in the first line.

```text
I am <YOUR NAME>, Member <NUMBER> of a 5-person student team. Help me set up and work on our project step by step. Ask me to paste command output when you need to see it. Do not invent results.

PROJECT
- Genomes to Fields (G2F) 2026 maize yield prediction. For each (Env, Hybrid) pair in 2026 we predict grain yield in Mg/ha at 15.5% moisture (regression).
- OFFICIAL METRIC: Pearson r between predicted and true yield computed inside each environment (field-year), averaged over environments. Higher is better. Environment averages do not affect it; only ranking hybrids within each field matters. RMSE is a diagnostic only.
- Only 5 EvalAI submissions are allowed in total; only SAIF uploads.
- Team deadline: 20 Dec 2026. Member 1 (SAIF) is lead and does the final submission.
- Code: GitHub repo https://github.com/mjamalbscs24seecs/g2f-maize-2026 (Python package in src/g2f, notebooks in notebooks/, settings in configs/).
- Data, models and run outputs: Google Drive folder MyDrive/G2F_project/ (shared by SAIF; I add it to My Drive with "Organize > Add shortcut"). Never put data in git.
- Heavy work runs in Google Colab (GPU T4 for XGBoost). LightGBM runs on CPU.

DATA (already prepared, in G2F_project/processed/)
- train_features.parquet: 128,597 rows, one per (env, hybrid), years 2014-2025, 315 numeric + 4 categorical features, target yield_mg_ha.
- test_2026_features.parquet: 8,230 rows in submission-template order (row_idx).
- genotype_markers.parquet (2,425 markers per hybrid), genotype_pcs.parquet (50 PCs).
- g2f.data.load_train(cfg) renames columns to team style: env, hybrid, year, site, yield_mg_ha, geno_pc_01..50, soil_ph, wx0_29_tmean, ec_...

RULES (must follow)
1. Splits: validation years 2023 and 2024 (for year Y, train on all years < Y). 2025 is a sealed holdout; g2f.splits refuses it until configs/base.yaml has holdout_open: true (only Member 5 sets this, on 19 Dec). Always use g2f.splits, never filter years by hand.
2. A change counts only if it raises r_val_mean (mean within-environment r of 2023 and 2024) without lowering either year's r by more than 0.005. Optuna tuning maximises that mean.
3. Features must exist for 2026 too, and must not use yields from the year being predicted (site-history or genetic-value features are computed from earlier years only, inside each split).
4. Every experiment: run_dir = new_run(cfg, desc, owner) -> predictions for 2023+2024 -> log_run(run_dir, cfg, pred_df, notes) -> promote_if_best(run_dir). Results appear in G2F_project/runs/results_log.csv.
5. Naming: lowercase snake_case; feature prefixes wx_, soil_, mgmt_, ec_, geno_, gxe_, hist_; notebooks NN_<lane>_<topic>.ipynb; run folders YYYYMMDD_<model>_<desc>_<initials>; branches <lane>/<initials>-<topic> (lanes: setup, feat, model, eval, fix, docs). My initials: <sa|ma|mb|mc|md>.
6. Git: never push to main (it is protected). git checkout main && git pull -> new branch -> small commits -> git pull origin main -> push -> open a pull request -> Squash and merge -> delete branch. Notebook outputs are stripped by nbstripout. Never commit tokens, data or files over 5 MB.
7. Shared files (configs/base.yaml, src/g2f/paths.py, splits.py, evaluate.py, config.py) change only after telling SAIF in the team chat.

SETUP STEPS TO WALK ME THROUGH
a) Accept the GitHub invite. Clone the repo. In the repo: pip install -e ".[dev]" ; nbstripout --install ; pre-commit install. (If the file pre-commit-config.yaml exists without a dot, rename it to .pre-commit-config.yaml.)
b) Add the shared Drive folder G2F_project to My Drive (Organize > Add shortcut).
c) Create a GitHub fine-grained token: only repo g2f-maize-2026, permission Contents: Read and write. In Colab, key icon > Add new secret named GH_TOKEN, enable Notebook access.
d) In Colab: File > Open notebook > GitHub tab > mjamalbscs24seecs/g2f-maize-2026 > notebooks/20_gbdt_baseline_tuning.ipynb. Set OWNER to my initials in the first cell. Runtime > T4 GPU. Run the setup cell and sections 1 and 2. XGBoost should give within-environment r about 0.44 (2023) and 0.25 (2024), RMSE about 2.52 and 2.85. Do NOT use Colab "save to GitHub"; use File > Save a copy in Drive.
e) Then read docs/PROJECT_GUIDE.md and docs/IMPLEMENTATION_PLAN.md and my stage. Before my stage starts, read the latest docs/handoff/ note from the previous member.

When setup works, tell me "setup OK" and summarise my stage's tasks and the hand-off I must produce.
```

After setup works, paste the **task prompt** for your stage (Part 3) into the same chat.

---

## Part 2. Rules for every stage

- **Start of stage:** `git checkout main && git pull`, read the previous `docs/handoff/` note, check `runs/results_log.csv` and `runs/best/metrics.json` on Drive so you know the r_val_mean to beat.
- **During the stage:** one branch per piece of work, merged the same day. Log every experiment as a run.
- **End of stage (the hand-off), all four are required:**
  1. Your PRs are merged into `main`.
  2. Your outputs are on Drive (feature files, run folders).
  3. A note `docs/handoff/<N>_<initials>.md` is merged, with: what you changed, run IDs with r 2023 / r 2024 / r_val_mean (and RMSE as a diagnostic), what you tried that did not help, and what the next member must know.
  4. A message in the team chat: "Stage N done, best is `<run_id>` at r_val_mean X.XXX. Next: Member N+1."
- If you finish early, hand over early. If you are stuck for more than 2 hours, tell SAIF.

---

## Part 3. The stages

### Stage 1. Member 1, SAIF: registration, setup, tuning for r, first upload (Tue 15 Dec)

**Goal:** we are allowed to submit, everyone can run the code, and there is one honest tuned baseline that later stages must beat.

1. **Registration (first thing).** Confirm that all five members filled in the Step One form by 14 Dec and that the EvalAI team exists with the same team name. If anyone missed it, email maizegxeprediction@gmail.com today with the team name and the missing names, and ask whether a late registration can still be counted.
2. Invite Members 2-5 as collaborators (Settings → Collaborators). Share the `G2F_project` Drive folder (Editor).
3. Merge this plan, `docs/PROJECT_GUIDE.md` and the metric change (the code now scores and tunes on within-environment r) into `main`.
4. Reset `runs/best/` to the run with the highest r so far, `20261212_lgbm_baseline_sa` (r 0.445 / 0.257, mean 0.351):
   `shutil.rmtree(P.best); shutil.copytree(P.runs / "20261212_lgbm_baseline_sa", P.best)`
5. Run notebook 20 section 4 with `MODEL = "xgb"` (30 trials maximising mean r of 2023+2024, about 30-50 min on a T4), then section 5.
6. **EvalAI upload 1 of 5:** in Colab, after the setup cell, build a 2026 file from the best run. Opening the holdout here only lets the model *train* on 2014-2025; never score 2025 in this cell, and never merge `holdout_open: true` before Stage 5.
   ```python
   import yaml
   from g2f.data import load_train, load_test
   from g2f.splits import final_fit_rows
   from g2f.models.gbdt import GbdtModel
   from g2f.submission import make_submission
   cfg = yaml.safe_load((P.best / "config.yaml").read_text())
   cfg["split"]["holdout_open"] = True                      # this notebook only
   df, test = load_train(cfg), load_test(cfg)
   model = GbdtModel(cfg).fit(final_fit_rows(df, cfg))
   sub, path = make_submission(test, model.predict(test), model_name=f"{cfg['model']}_baseline")
   ```
   Download the CSV from `G2F_project/submissions/`, upload it on EvalAI (Upload file, **Public**). Purpose: prove the pipeline end to end and get real 2026 feedback early. Record the leaderboard r in the hand-off.
7. Hand-off: `docs/handoff/1_sa.md`.

**Task prompt:**
```text
My stage is Stage 1 (Member 1, SAIF). Help me: (1) check that our whole team registered for the competition by 14 Dec and our EvalAI team name matches, (2) invite the team and merge the plan and metric-change PR, (3) reset runs/best to 20261212_lgbm_baseline_sa, (4) run Optuna on XGBoost maximising mean within-environment r of 2023+2024 (notebook 20 sections 4-5), (5) build a 2026 submission CSV from the best run, check it with g2f.submission.check_submission and upload it to EvalAI as Public (attempt 1 of 5), and (6) write docs/handoff/1_sa.md.
```

### Stage 2. Ibrahim, Member 2 (`ma`): genetics (Wed 16 Dec)

**Done (24 Dec, PR #11):** field-centred target, limit on the number of genetic PCs, parent effects inside each split, and a comparison script (`experiments/stage2_genetics.py`: six recipes, four years, three seeds). The recipe chosen on 2021 and 2022 gave mean r 0.3700 on 2023 and 2024, against 0.3694 for the team recipe: no gain (difference +0.0006, 95% interval -0.006 to +0.007). `configs/final.yaml` stays. Details: `docs/handoff/2_ma.md`. The list below is the original plan.

**Goal:** raise the competition metric. Within-environment r is only about 0.25 in 2024, and genetics is what separates hybrids grown in the same field. This is the most important stage.

1. `src/g2f/models/genomic.py` with `MarkerRidge`: ridge regression from the 2,425 markers (`genotype_markers.parquet`) to each hybrid's yield *after removing the environment mean* (yield minus that env's mean). Choose alpha by cross-validation on training years.
2. Genetic value feature `geno_gv`: for each validation year Y, fit `MarkerRidge` on years < Y and predict for every hybrid (works for new hybrids because it uses markers). For 2026, fit on years ≤ 2025. This must happen **inside** the split, so add a hook to `g2f.models.gbdt.validate` (for example `pre_fit=add_genetic_value`) rather than a fixed column.
3. Parent effects: `geno_p1_mean`, `geno_p2_mean` = mean env-adjusted yield of hybrids sharing each parent in training years (same per-split rule).
4. **Environment-centred target.** Because the score ignores each environment's mean, try training the GBDT on `yield - env mean` (add `target_mode: env_centered` to the config and handle it in `GbdtModel.fit`; predictions are then deviations, which is fine for r). For the submission, add back a predicted environment mean so the yields stay realistic (Mg/ha at 15.5%).
5. Test 10, 20 and 50 genetic PCs, and `geno_gv` alone vs with PCs.
6. Keep only what raises r on both years. Save genetic features as `features_v2_*` on Drive (or the hook plus config if computed per split), set `feature_version: v2`, log runs, hand-off `docs/handoff/2_ma.md`.

**Task prompt:**
```text
My stage is Stage 2 (Member 2, initials ma): genetics. The competition metric is mean within-environment Pearson r, so ranking hybrids inside each field is what matters. Starting from main, help me (1) write src/g2f/models/genomic.py with a MarkerRidge model on the 2,425-marker matrix predicting env-mean-adjusted yield, (2) add a geno_gv genetic-value feature computed inside each split (fit on years before the validation year; for 2026 fit on <=2025) via a pre_fit hook in g2f.models.gbdt.validate, (3) add parent-mean features, (4) try an environment-centred target (yield minus env mean) in GbdtModel, (5) compare 10/20/50 PCs, keeping only what raises within-environment r on both 2023 and 2024, and (6) produce features_v2 / the hook, set feature_version, log runs and write docs/handoff/2_ma.md. No feature may use yields from the year being predicted.
```

### Stage 3. Abbas, Member 3 (`mb`): environment features and gene × environment (Thu 17 Dec)

**Goal:** a cleaner feature set plus interaction features that help rank hybrids *within* a field. Note: a feature that is the same for every hybrid in a field (soil, that field's weather) cannot change the ranking inside it by itself; it only helps through interactions with genetics (G×E). Judge every change by r, not RMSE.

1. Create `notebooks/10_features_importance.ipynb`:
   - Permutation importance of the current best model on 2023 and 2024 (shuffle one feature, measure the drop in within-environment r).
   - SHAP summary for the top 30 features (`pip install shap`; use a 5,000-row sample).
   - Group ablation: retrain the baseline XGBoost without each group (`wx`, `soil`, `ec`, `geno_pc`, site and management, `has_` flags) and log each as a run with `desc="ablate_<group>"`.
2. Drop near-duplicates: among pairs with |correlation| > 0.95, keep the one with higher importance (expect many `ec_` columns to go).
3. Add new features in `src/g2f/features/` (one module per group, each a function `add_<name>(df) -> df`):
   - `weather.py`: heat days above 35 °C and rain in a window around flowering (about days 55-75 after planting), a simple water deficit (rain minus evapotranspiration proxy), GDD to flowering. Built from the daily weather file the same way as the data prep notebook.
   - `history.py`: `hist_site_mean_yield` = mean yield of that site in earlier years only (for a 2023 row, years ≤ 2022). Must be computed per split, never using the row's own year.
   - `mgmt.py`: planting date relative to the site's usual planting date.
4. G×E features: products of the top 5 genetic PCs and `geno_gv` (from Stage 2) with the top 5 weather features (`gxe_pc01_x_wx_heat_flw`...).
5. Keep a feature group only if it raises within-environment r on **both** 2023 and 2024 (log each test as a run).
6. Write `features_v3_train.parquet` and `features_v3_test.parquet` to `processed/` (same row order, same id columns), add `docs/feature_changelog.md`, and change `feature_version: v3` in `configs/base.yaml` (tell SAIF).
7. Rerun the best Stage 2 model on v3 and log it. Hand-off: `docs/handoff/3_mb.md`.

**Task prompt:**
```text
My stage is Stage 3 (Member 3, initials mb): environment features and G x E. The competition metric is mean within-environment Pearson r, so a field-level feature only helps through interactions with genetics. Starting from main and the current best run, help me (1) build notebooks/10_features_importance.ipynb with permutation importance, SHAP and group ablation logged as runs, (2) remove near-duplicate features (|r| > 0.95), (3) add new feature modules in src/g2f/features/ (flowering-window heat and rain, water deficit, site history from earlier years only, relative planting date), (4) add G x E interaction features (top genetic PCs and geno_gv x top weather features), keeping a group only if within-environment r improves on both 2023 and 2024, (5) write processed/features_v3_train.parquet and features_v3_test.parquet plus docs/feature_changelog.md, set feature_version: v3, and (6) write docs/handoff/3_mb.md. Watch carefully for leakage: no feature may use yields from the year being predicted.
```

### Stage 4. Ibrahim and Sana Ur Rehman, Members 2 and 4 (`mc`): final model tuning (Fri 18 Dec)

**Done (24 Dec, PR #12):** seed averaging (`src/g2f/seed_average.py`), a tuning script (`experiments/stage4_tuning.py`) and notebook 20 section 8. LightGBM and XGBoost had 30 trials each, tuned on 2021 and 2022 and checked on 2023 and 2024. No tuned model beat the untuned centred LightGBM. Tuned XGBoost beat untuned XGBoost by 0.011 (0.003 to 0.020). Averaging centred LightGBM with the marker ridge score gained 0.007 (0.001 to 0.013) over 2019 to 2024, a small and uncertain gain. Details: `docs/handoff/4_mc.md`. The list below is the original plan.

**Goal:** the strongest single models on the final features, with saved predictions for blending.

1. Tune XGBoost (GPU) and LightGBM on the final feature version with notebook 20 section 4 (maximises mean within-environment r of 2023+2024). Use 30 trials each; run LightGBM on the lab PC if possible.
2. For the best 2-3 settings, train with 3 seeds (42, 7, 2026) and average predictions; log each averaged model as a run (`desc="tuned_seedavg"`).
3. Optional quick check: CatBoost with default settings, logged as a run.
4. Make sure every candidate run folder has `pred_val.parquet` (2023 and 2024). Write `configs/<model>_tuned.yaml` for each candidate.
5. Hand-off `docs/handoff/4_mc.md`: table of candidates with r 2023 / r 2024 / r_val_mean (RMSE as a diagnostic).

**Task prompt:**
```text
My stage is Stage 4 (Member 4, initials mc): final tuning. Using main and the final feature_version, help me tune XGBoost and LightGBM with Optuna maximising mean within-environment r of 2023+2024 (notebook 20 section 4, 30 trials each), retrain the best 2-3 settings with seeds 42, 7 and 2026 and average them, optionally try CatBoost, log every candidate as a run with pred_val.parquet saved, write configs/<model>_tuned.yaml for each, and write docs/handoff/4_mc.md with a results table.
```

### Stage 5. Ibrahim and Umer, Members 2 and 5 (`md`): blend, holdout check, final recipe (Sat 19 Dec)

**Goal:** choose the final recipe honestly and prove the submission file is valid.

1. `notebooks/40_eval_blend.ipynb`: load `pred_val.parquet` of the candidates; standardise each model's predictions within each environment (z-score) before blending, because r is computed per environment; find blend weights (non-negative, summing to 1) that maximise mean within-environment r on 2023, check on 2024; also try the simple average. Log the blend as a run (`model: blend`).
2. Open the holdout: set `holdout_open: true` in `configs/base.yaml` (PR, tell SAIF). Score at most 5 candidates plus the blend on 2025 (fit on 2014-2024) with `g2f.splits.holdout_split`. This is done **once**.
3. Pick the final recipe (highest r_val_mean that also holds up on 2025 r) and write `configs/final.yaml` (model list, params, blend weights, feature version).
4. Extend `notebooks/90_final_train_predict.ipynb` to train every model in `final.yaml` on 2014-2025 and blend them.
5. Dry run: produce the 2026 CSV with `g2f.submission.make_submission` (checks 8,230 rows, template order, unchanged headers, no missing or negative values). Write the rules from the "Competition facts" table into `docs/competition_rules.md`.
6. Hand-off `docs/handoff/5_md.md` with the final recipe, 2025 scores, and the dry-run CSV path.

**Task prompt:**
```text
My stage is Stage 5 (Member 5, initials md): evaluation and final recipe. Help me (1) build notebooks/40_eval_blend.ipynb that blends the candidate runs' pred_val.parquet after z-scoring predictions within each environment (weights maximising mean within-environment r on 2023, checked on 2024, plus a simple average) and logs the blend as a run, (2) open the 2025 holdout once via configs/base.yaml holdout_open: true and score at most 5 candidates plus the blend, (3) write configs/final.yaml, (4) extend notebooks/90_final_train_predict.ipynb to train and blend all final models on 2014-2025, (5) do a submission dry run with g2f.submission.make_submission and record EvalAI rules in docs/competition_rules.md, and (6) write docs/handoff/5_md.md.
```

### Stage 6. Member 1, SAIF: final submission (Sun 20 Dec)

1. Review `docs/handoff/5_md.md` and `configs/final.yaml`.
2. Run `notebooks/90_final_train_predict.ipynb` in Colab: retrain on 2014-2025, predict 2026, write `submissions/submission_20261220_<model>.csv` (checks run automatically).
3. **EvalAI upload (attempt 2 or 3 of 5):** Upload file, visibility **Public**. Save the confirmation screenshot and the leaderboard r to Drive. Keep at least 2 attempts unused for improvements before 15 Jan 2027.
4. Tag the exact commit: `git tag v1.0 && git push origin v1.0`. Update the README results table.

**Task prompt:**
```text
My stage is Stage 6 (Member 1, SAIF): final submission. Help me run notebooks/90_final_train_predict.ipynb with configs/final.yaml (train on 2014-2025, predict 2026), check the submission CSV, upload it to EvalAI as Public (we only have 5 attempts in total), tag the commit v1.0 and update the README results table.
```

---

## Part 4. Using the 5 EvalAI submissions

| Attempt | When | What | Why |
|---|---|---|---|
| 1 | Stage 1 (15-16 Dec) | Tuned baseline | Proves the file and upload work; first real 2026 feedback |
| 2 | After Stage 3 (17-18 Dec), optional | Best model with genetics + G×E | Checks that validation gains carry over to 2026 |
| 3 | Stage 6 (20 Dec) | Final recipe | The course deliverable |
| 4-5 | Until 15 Jan 2027 | Only clear improvements | The best of all attempts counts |

Only SAIF uploads. Before every upload, run `g2f.submission.check_submission` and keep the CSV in `G2F_project/submissions/` with its run ID in the name. Do not pick models by leaderboard score alone; 23 environments is a small sample, so validation r on 2023+2024 still decides.

## Part 5. Fallbacks

| If... | Then |
|---|---|
| A stage runs late | The next member starts from whatever is merged; unmerged work is dropped, not waited for. |
| A new feature or model does not beat the best on both years | It is logged and left out. That is a valid result; note it in the hand-off. |
| Colab GPU quota runs out | Use the other account (shared Drive), or the lab PC (set `G2F_ROOT`). Optuna studies resume from `runs/optuna_*.db`. |
| Stage 5 cannot finish | SAIF submits the single best run from `runs/best/` using notebook 90. |
| Submission rejected for format | It does not use up an attempt. Fix with `g2f.submission.check_submission` and upload again. |
| A team member missed the 14 Dec registration | Email maizegxeprediction@gmail.com immediately with the team name and member names. |
