"""Score up to three recipes on 2023 and 2024 against the starting blend. Locked. Not part of the search loop.

    python autoresearch/confirm.py RECIPE.json --name NAME       (AR_ROOT holds confirm/ and static/)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoresearch.evaluate_candidate import HERE, SEEDS, check_locked, compare  # noqa: E402

YEARS, LIMIT, LOG = [2023, 2024], 3, HERE / "confirm_log.tsv"


def register(recipe: dict, name: str, log: Path = LOG) -> None:
    """Write the call to the log before scoring. A fourth different recipe is refused."""
    key = json.dumps(recipe, sort_keys=True)
    old = {line.split("\t")[2] for line in log.read_text().splitlines()} if log.exists() else set()
    if key not in old and len(old) >= LIMIT:
        raise SystemExit(f"{LIMIT} recipes were already scored on the confirm years")
    with log.open("a", newline="\n") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{name}\t{key}\n")


def main() -> None:
    from autoresearch.candidate import START

    a = argparse.ArgumentParser()
    a.add_argument("recipe", type=Path)
    a.add_argument("--name", required=True)
    args = a.parse_args()
    check_locked()
    root, recipe = Path(os.environ["AR_ROOT"]), json.loads(args.recipe.read_text())
    register(recipe, args.name)
    res = compare(root / "confirm", root / "static", YEARS, {"candidate": recipe, "incumbent": START}, SEEDS["full"])
    d = res["diff"]
    res["passes_team_rule"] = d["mean"] > 0 and min(d["by_year"].values()) >= -0.005
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
