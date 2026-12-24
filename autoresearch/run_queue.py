"""Run a queue of experiments: screen, full run, seed repeat and shuffle control, with the fixed accept rules.

    python autoresearch/run_queue.py QUEUE.json OUT_DIR

QUEUE.json is a list of {id, hypothesis, group, change, patch}. Each patch is applied to the current incumbent, so
later experiments build on accepted ones. Finished ids are skipped. A gain above 0.02 is not accepted: status suspect.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "src")]
from autoresearch.candidate import START, change  # noqa: E402
from autoresearch.evaluate_candidate import accepts  # noqa: E402

LIMIT = {"screen": 20 * 60, "full": 60 * 60, "repeat": 60 * 60}
COLUMNS = ("id commit parent_id hypothesis change r_2019 r_2020 r_2021 r_2022 r_mean delta ci_low ci_high "
           "delta_new_seasons seeds minutes status note").split()


def score(out: Path, name: str, mode: str, shuffle=False) -> dict:
    res = out / f"{name}_{mode}{'_shuffle' if shuffle else ''}.json"
    cmd = [sys.executable, "-W", "ignore", str(HERE / "evaluate_candidate.py"), str(out / f"{name}.json"),
           "--incumbent", str(out / f"{name}_parent.json"), f"--{mode}", "--out", str(res)]
    with (out / "runs.log").open("a") as log:
        subprocess.run(cmd + ["--shuffle"] * shuffle, check=True, timeout=LIMIT[mode], stdout=log, stderr=log)
    return json.loads(res.read_text())


def experiment(out: Path, name: str) -> tuple[str, dict | None, str, list]:
    """(status, last unshuffled result, note, seeds)."""
    res = score(out, name, "screen")
    if res["diff"]["mean"] <= 0:
        return "rejected", res, "screen", [42]
    res = score(out, name, "full")
    if not accepts(res["diff"]):
        return "rejected", res, "full run", res["seeds"]
    again, control = score(out, name, "repeat"), score(out, name, "screen", shuffle=True)
    note = f"repeat {again['diff']['mean']:+.4f}, shuffled r {control['candidate']['mean']:+.4f}"
    if again["diff"]["mean"] < 0.003 or abs(control["candidate"]["mean"]) > 0.035:
        return "rejected", res, note, res["seeds"]
    return ("suspect" if res["diff"]["mean"] > 0.02 else "accepted"), res, note, res["seeds"]


def main() -> None:
    queue, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table, state = out / "results.tsv", out / "incumbent.json"
    if not table.exists():
        table.write_text("\t".join(COLUMNS) + "\n")
    if not state.exists():
        state.write_text(json.dumps({"id": "start", "recipe": START}))
    done = {line.split("\t")[0] for line in table.read_text().splitlines()[1:]}
    for e in queue:
        if e["id"] in done:
            continue
        now, t0 = json.loads(state.read_text()), time.time()
        recipe = change(now["recipe"], e["patch"])
        (out / f"{e['id']}.json").write_text(json.dumps(recipe))
        (out / f"{e['id']}_parent.json").write_text(json.dumps(now["recipe"]))
        try:
            status, res, note, seeds = experiment(out, e["id"])
        except subprocess.TimeoutExpired:
            status, res, note, seeds = "timeout", None, "", []
        except subprocess.CalledProcessError:
            status, res, note, seeds = "crashed", None, "see runs.log", []
        row = {"id": e["id"], "commit": os.environ.get("AR_COMMIT", ""), "parent_id": now["id"], "hypothesis": e["hypothesis"],
               "change": json.dumps(e["patch"]), "seeds": ",".join(map(str, seeds)), "status": status, "note": note,
               "minutes": round((time.time() - t0) / 60, 1)}
        if res:
            row |= {f"r_{y}": v for y, v in res["candidate"]["r"].items()}
            d = res["diff"]
            row |= {"r_mean": res["candidate"]["mean"], "delta": d["mean"], "ci_low": d["low"], "ci_high": d["high"],
                    "delta_new_seasons": d["new_seasons"]}
        with table.open("a") as f:
            f.write("\t".join(str(row.get(c, "")).replace("\t", " ") for c in COLUMNS) + "\n")
        if status == "accepted":
            state.write_text(json.dumps({"id": e["id"], "recipe": recipe}))
        print(time.strftime("%H:%M:%S"), e["id"], status, row.get("delta", ""), note, flush=True)
    print("QUEUE_DONE", flush=True)


if __name__ == "__main__":
    main()
