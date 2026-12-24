"""Write data roots with later years removed: python autoresearch/make_roots.py FULL_ROOT AR_ROOT [search|confirm]

FULL_ROOT holds processed/ from notebook 00 and raw/ with the organisers' files. Prints row counts, never yields.
The machine of the search loop must hold `search` and `static` only.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

LAST_YEAR = {"search": 2022, "confirm": 2024}
TRAIT = "1_Training_Trait_Data_2014_2025.csv"
GENOTYPES = ["genotype_markers.parquet", "genotype_pcs.parquet"]


def make(full: Path, out: Path, name: str) -> None:
    last, root = LAST_YEAR[name], out / name
    (root / "processed").mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(full / "processed/train_features.parquet")
    table = table[table["Year"] <= last]
    assert table["Year"].max() == last
    table.to_parquet(root / "processed/train_features.parquet", index=False)
    print(name, "table", table.groupby("Year").size().to_dict())
    if (full / "raw" / TRAIT).exists():
        plots = pd.read_csv(full / "raw" / TRAIT, low_memory=False)
        plots = plots[plots["Year"] <= last]
        assert plots["Year"].max() == last
        (root / "raw").mkdir(exist_ok=True)
        plots.to_csv(root / "raw" / TRAIT, index=False)
        print(name, "plots", plots.groupby("Year").size().to_dict())


if __name__ == "__main__":
    full, out, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or list(LAST_YEAR)
    static = out / "static/processed"
    static.mkdir(parents=True, exist_ok=True)
    for f in GENOTYPES:
        shutil.copy(full / "processed" / f, static / f)
    for name in names:
        make(full, out, name)
