"""One folder per experiment on Drive + a shared results_log.csv rebuilt from those folders.

    run_dir = new_run(cfg, desc="optuna_t50", owner="ma")
    ... train, predict validation years into pred_df (env, hybrid, year, yield_mg_ha, pred) ...
    log_run(run_dir, cfg, pred_df, notes="lgbm optuna 50 trials")

Each run writes its own metrics.json, so five people never overwrite one file at the same time.
results_log.csv is regenerated from runs/*/metrics.json every time someone logs a run, sorted by
r_val_mean (mean within-environment Pearson r of 2023 and 2024, the competition metric; higher is better).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from .evaluate import score_predictions
from .paths import P

OWNERS = {"sa", "ma", "mb", "mc", "md"}
LOG_COLUMNS = ["run_id", "date", "owner", "model", "config_name", "feature_version", "git_commit",
               "r_val_mean", "r_within_site_2023", "r_within_site_2024",
               "rmse_val_mean", "rmse_2023", "rmse_2024",
               "r_within_site_2025", "rmse_2025", "notes"]


def _r_mean(m: dict):
    """Mean within-environment r over 2023 and 2024, or None unless both years have a valid score.

    Computed from the yearly values, not from the stored r_val_mean: that one can come from a single year,
    and runs logged before it existed do not have it."""
    vals = [m.get(f"r_within_site_{y}") for y in (2023, 2024)]
    if any(v is None or not math.isfinite(v) for v in vals):
        return None
    return round(sum(vals) / len(vals), 4)


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[2]
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "src", "configs"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def new_run(cfg: dict, desc: str, owner: str, date: str | None = None) -> Path:
    """Create runs/<YYYYMMDD>_<model>_<desc>_<owner>/ and save the config in it."""
    if owner not in OWNERS:
        raise ValueError(f"owner must be one of {sorted(OWNERS)} (sa = SAIF, ma..md = Members A-D)")
    desc = re.sub(r"[^a-z0-9_]+", "_", desc.lower()).strip("_")
    date = date or dt.date.today().strftime("%Y%m%d")
    base = f"{date}_{cfg['model']}_{desc}_{owner}"
    run_dir, i = P.runs / base, 2
    while run_dir.exists():                      # same name twice in a day -> _v2, _v3 ...
        run_dir, i = P.runs / f"{base}_v{i}", i + 1
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return run_dir


def log_run(run_dir: Path, cfg: dict, pred_df: pd.DataFrame, notes: str = "") -> dict:
    """Save predictions + metrics.json for this run and refresh results_log.csv. Returns the metrics."""
    run_dir = Path(run_dir)
    need = {"env", "hybrid", "year", cfg["target"], "pred"}
    missing = need - set(pred_df.columns)
    if missing:
        raise ValueError(f"pred_df is missing columns {sorted(missing)}")
    holdout_year = cfg["split"]["holdout_year"]
    val = pred_df[pred_df["year"] != holdout_year]
    hold = pred_df[pred_df["year"] == holdout_year]
    if len(val):
        val[list(need)].to_parquet(run_dir / "pred_val.parquet", index=False)
    if len(hold):
        hold[list(need)].to_parquet(run_dir / "pred_holdout.parquet", index=False)

    owner = run_dir.name.split("_")[-1] if not re.search(r"_v\d+$", run_dir.name) else run_dir.name.split("_")[-2]
    record = {
        "run_id": run_dir.name,
        "date": dt.date.today().isoformat(),
        "owner": owner,
        "model": cfg.get("model", ""),
        "config_name": cfg.get("config_name", ""),
        "feature_version": cfg.get("feature_version", ""),
        "git_commit": _git_commit(),
        **score_predictions(pred_df, cfg["target"]),
        "notes": notes,
    }
    (run_dir / "metrics.json").write_text(json.dumps(record, indent=2))
    rebuild_log()
    return record


def rebuild_log() -> pd.DataFrame:
    rows = []
    for f in sorted(P.runs.glob("*/metrics.json")):
        if f.parent.name == "best":
            continue
        try:
            m = json.loads(f.read_text())
            m["r_val_mean"] = _r_mean(m)
            rows.append(m)
        except json.JSONDecodeError:
            print(f"skipping unreadable {f}")
    log = pd.DataFrame(rows)
    for c in LOG_COLUMNS:
        if c not in log.columns:
            log[c] = pd.NA
    log = log[LOG_COLUMNS + [c for c in log.columns if c not in LOG_COLUMNS]]
    if len(log):
        log = log.sort_values("r_val_mean", ascending=False, na_position="last")   # higher r is better
    P.runs.mkdir(parents=True, exist_ok=True)
    log.to_csv(P.results_log, index=False)
    return log


def leaderboard(n: int = 15) -> pd.DataFrame:
    cols = ["run_id", "owner", "model", "feature_version", "r_val_mean", "r_within_site_2023",
            "r_within_site_2024", "rmse_2023", "rmse_2024", "notes"]
    return rebuild_log()[cols].head(n).reset_index(drop=True)


def promote_if_best(run_dir: Path, tolerance: float = 0.005) -> bool:
    """Copy this run to runs/best/ only if it RAISES the mean within-environment r of 2023 and 2024
    (the competition metric) AND neither year's r is lower than the current best by more than `tolerance`.
    A run without a valid r for both years is never promoted, and never blocks a run that has one."""
    run_dir = Path(run_dir)
    mine = json.loads((run_dir / "metrics.json").read_text())
    best_file = P.best / "metrics.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else None
    my_r = _r_mean(mine)
    if my_r is None:
        print("not promoted: needs a valid within-environment r for both 2023 and 2024")
        return False
    best_r = _r_mean(best) if best else None
    if best_r is not None:
        reasons = []
        if my_r <= best_r:
            reasons.append(f"mean r {my_r} <= best {best_r}")
        for k in ("r_within_site_2023", "r_within_site_2024"):
            if mine[k] < best[k] - tolerance:
                reasons.append(f"{k} {mine[k]} lower than best {best[k]}")
        if reasons:
            print(f"not promoted (best is still {best['run_id']}): " + "; ".join(reasons))
            return False
    if P.best.exists():
        shutil.rmtree(P.best)
    shutil.copytree(run_dir, P.best)
    was = best["run_id"] if best else None
    print(f"NEW BEST {run_dir.name}: mean within-env r {my_r} (was {was}). Tell the team chat.")
    return True
