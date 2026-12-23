"""LightGBM and XGBoost behind one interface. Owner: Member A.

    model = GbdtModel(cfg).fit(fit_df)
    pred = model.predict(val_df)
    pred_df = validate(cfg, df)            # both validation years, ready for log_run
    study = tune(cfg, df, n_trials=30)     # Optuna maximising mean within-env r of 2023 and 2024

Configs with genetic_score.enabled: true (e.g. lgbm_geno_gv) get the geno_gv feature added inside
every split by g2f.features.genetic.prepare_split. Outside validate/tune (holdout, final fit) call
prepare_split yourself, as notebook 90 does.

target_mode: env_centered trains on yield minus the field's mean yield, because the metric only ranks hybrids
inside a field. predict still returns Mg/ha: the site's mean field yield in the fit years is added back.
"""
from __future__ import annotations

import shutil
import subprocess
import time

import numpy as np
import pandas as pd

from ..data import feature_columns
from ..evaluate import rmse, within_env_r
from ..features.genetic import prepare_split
from .genomic import env_deviation
from ..splits import validation_split


def has_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        ["nvidia-smi"], capture_output=True).returncode == 0


class GbdtModel:
    def __init__(self, cfg: dict, params: dict | None = None):
        self.cfg = cfg
        self.kind = cfg["model"]
        if self.kind not in ("xgb", "lgbm"):
            raise ValueError(f"GbdtModel handles model: xgb or lgbm, got {self.kind}")
        self.params = {**cfg.get("params", {}), **(params or {})}
        self.target = cfg["target"]
        mode = cfg.get("target_mode", "absolute")
        if mode not in ("absolute", "env_centered"):
            raise ValueError(f"target_mode must be absolute or env_centered, got {mode}")
        self.centred = mode == "env_centered"

    def _x(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.num_cols + self.cat_cols].copy()
        for c in self.cat_cols:
            x[c] = pd.Categorical(x[c], categories=self.categories[c])
        return x

    def _build(self):
        seed = self.cfg["seed"]
        if self.kind == "xgb":
            import xgboost as xgb
            return xgb.XGBRegressor(tree_method="hist", device="cuda" if has_gpu() else "cpu",
                                    enable_categorical=True, random_state=seed, **self.params)
        import lightgbm as lgb
        return lgb.LGBMRegressor(random_state=seed, verbose=-1, **self.params)

    def fit(self, df: pd.DataFrame) -> "GbdtModel":
        self.num_cols, self.cat_cols = feature_columns(df, self.cfg)
        self.categories = {c: sorted(df[c].dropna().astype(str).unique()) for c in self.cat_cols}
        df = df.dropna(subset=[self.target])
        x = self._x(df.assign(**{c: df[c].astype(str) for c in self.cat_cols}))
        if self.centred:
            self._fit_levels(df)
        self.model = self._build().fit(x, env_deviation(df, self.target) if self.centred else df[self.target])
        return self

    def _fit_levels(self, df: pd.DataFrame) -> None:
        """Mean field yield per site, per state and overall (every field counts once, whatever its size)."""
        fields = df.groupby("env").agg({self.target: "mean", "site": "first", "state": "first"})
        self.levels = {c: fields.groupby(c)[self.target].mean() for c in ("site", "state")}
        self.overall_level = float(fields[self.target].mean())

    def _level(self, df: pd.DataFrame) -> np.ndarray:
        """Expected field yield: the site's mean, else the state's, else overall. Constant inside a field."""
        by_site, by_state = (df[c].map(self.levels[c]) for c in ("site", "state"))
        return by_site.fillna(by_state).fillna(self.overall_level).to_numpy(float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = self._x(df.assign(**{c: df[c].astype(str) for c in self.cat_cols}))
        p = self.model.predict(x)
        return p + self._level(df) if self.centred else p

    def feature_importance(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=self.num_cols + self.cat_cols).sort_values(
            ascending=False)


def validate(cfg: dict, df: pd.DataFrame, params: dict | None = None, years=None, verbose=True) -> pd.DataFrame:
    """Fit on years < Y and predict Y for each validation year. Returns env, hybrid, year, target, pred.
    Per-split features (geno_gv when cfg has genetic_score.enabled) are built from the fit years only."""
    out = []
    for year in years or cfg["split"]["val_years"]:
        fit, val = prepare_split(cfg, *validation_split(df, cfg, year), verbose=verbose)
        t0 = time.time()
        model = GbdtModel(cfg, params).fit(fit)
        p = model.predict(val)
        if verbose:
            print(f"{cfg['model']} {year}: RMSE {rmse(val[cfg['target']], p):.4f}  ({time.time() - t0:.0f}s)")
        out.append(val[["env", "hybrid", "year", cfg["target"]]].assign(pred=p))
    return pd.concat(out, ignore_index=True)


def search_space(trial, kind: str) -> dict:
    if kind == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50, log=True),
            "gamma": trial.suggest_float("gamma", 0, 5),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 3000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 0.9),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
    }


def tune(cfg: dict, df: pd.DataFrame, n_trials: int | None = None, storage: str | None = None,
         study_name: str | None = None):
    """Optuna search that MAXIMISES the mean within-environment Pearson r over cfg.optuna.tune_years
    (default 2023 and 2024). That is the official competition metric. RMSE per year is stored in each
    trial's user_attrs as a diagnostic.

    Tuning on one year only overfits that season (12 Dec: 2023 improved, 2024 got worse), so a setting
    must work in both seasons. storage="sqlite:///.../runs/optuna.db" lets a study resume after a disconnect.
    """
    import optuna

    opt = cfg.get("optuna", {})
    years = opt.get("tune_years") or ([opt["tune_year"]] if "tune_year" in opt else cfg["split"]["val_years"])
    n_trials = n_trials or opt.get("n_trials", 30)
    splits = {y: prepare_split(cfg, *validation_split(df, cfg, y)) for y in years}   # geno_gv once per year
    target = cfg["target"]

    def objective(trial):
        params = search_space(trial, cfg["model"])
        rs = []
        for y, (fit, val) in splits.items():
            p = GbdtModel(cfg, params).fit(fit).predict(val)
            r = within_env_r(val[["env", target]].assign(pred=p), target)
            trial.set_user_attr(f"r_{y}", round(r, 4))
            trial.set_user_attr(f"rmse_{y}", round(rmse(val[target], p), 4))
            rs.append(r)
        return float(np.mean(rs))

    study = optuna.create_study(direction="maximize", study_name=study_name, storage=storage,
                                load_if_exists=storage is not None,
                                sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    remaining = max(0, n_trials - len([t for t in study.trials if t.state.is_finished()]))
    study.optimize(objective, n_trials=remaining, show_progress_bar=True)
    best = study.best_trial
    print(f"best mean within-env r over {years}: {best.value:.4f} | {best.user_attrs}")
    return study
