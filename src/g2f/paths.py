"""Every Google Drive path the project uses. No other file may hard-code a path.

Teammates whose Drive folder sits somewhere else set the environment variable once:
    import os; os.environ["G2F_ROOT"] = "/content/drive/MyDrive/Shared/G2F_project"
"""
from __future__ import annotations

import os
from pathlib import Path


def _root() -> Path:
    return Path(os.environ.get("G2F_ROOT", "/content/drive/MyDrive/G2F_project"))


class _Paths:
    @property
    def root(self) -> Path:
        return _root()

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def best(self) -> Path:
        return self.runs / "best"

    @property
    def results_log(self) -> Path:
        return self.runs / "results_log.csv"

    @property
    def submissions(self) -> Path:
        return self.root / "submissions"

    @property
    def feature_list(self) -> Path:
        return self.processed / "feature_list.csv"

    def features(self, version: str = "v1", part: str = "train") -> Path:
        """features_<version>_<part>.parquet, part = 'train' or 'test'.

        For v1 it falls back to the data-prep notebook's original names
        (train_features.parquet, test_2026_features.parquet) until they are renamed.
        """
        new = self.processed / f"features_{version}_{part}.parquet"
        if new.exists() or version != "v1":
            return new
        legacy = {"train": "train_features.parquet", "test": "test_2026_features.parquet"}[part]
        return self.processed / legacy

    @property
    def genotype_pcs(self) -> Path:
        return self.processed / "genotype_pcs.parquet"

    @property
    def genotype_markers(self) -> Path:
        return self.processed / "genotype_markers.parquet"


P = _Paths()
