#!/bin/bash
# Phase 1 and 2 in one background job. Start it again after a stop: finished steps are skipped.
cd "$(dirname "$0")/.." || exit 1
A=/content/ar; O=$A/out; mkdir -p $O; export AR_ROOT=$A AR_CACHE=$A/cache PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONPATH=src
stamp() { echo "$(date +%H:%M:%S) $1" | tee -a $O/status.txt; }
stamp START
pip install -q catboost optuna > $O/pip.txt 2>&1
if [ ! -f $A/search/processed/train_features.parquet ]; then
  python -W ignore autoresearch/colab_prep.py $A/full > $O/prep.txt 2>&1 || { stamp PREP_FAILED; exit 1; }
  python autoresearch/make_roots.py $A/full $A search > $O/roots.txt 2>&1 || { stamp ROOTS_FAILED; exit 1; }
  rm -rf $A/full                                   # the machine of the loop keeps no season after 2022
fi
stamp ROOTS_DONE
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests > $O/tests.txt 2>&1; stamp "TESTS $(tail -1 $O/tests.txt)"
if [ ! -f $O/base_control.json ]; then
  python - <<'PY'
import json, sys
sys.path[:0] = [".", "src"]
from autoresearch import candidate as c
for n in ("START", "BLEND_70_30", "TEAM_FINAL"):
    json.dump(getattr(c, n), open(f"/content/ar/out/{n}.json", "w"))
PY
  E="python -W ignore autoresearch/evaluate_candidate.py"
  $E $O/TEAM_FINAL.json --incumbent $O/BLEND_70_30.json --full --out $O/base_final.json >> $O/base.log 2>&1 || { stamp BASE_FAILED; exit 1; }
  $E $O/START.json --incumbent $O/BLEND_70_30.json --full --out $O/base_start.json >> $O/base.log 2>&1 || { stamp BASE_FAILED; exit 1; }
  $E $O/START.json --screen --shuffle --out $O/base_control.json >> $O/base.log 2>&1 || { stamp BASE_FAILED; exit 1; }
fi
stamp BASE_DONE
python - <<'PY' || { stamp "BASE_DIFFERS: stop"; exit 1; }
import json, sys
want = {"base_final": ("candidate", [.232, .092, .335, .352]), "base_start": ("candidate", [.246, .134, .348, .389])}
bad = 0
for f, (k, w) in {**want, "base_start ": ("incumbent", [.232, .101, .347, .375])}.items():
    got = list(json.load(open(f"/content/ar/out/{f.strip()}.json"))[k]["r"].values())
    print(f, k, got, "expected", w)
    bad += any(abs(a - b) > 0.01 for a, b in zip(got, w))
r = json.load(open("/content/ar/out/base_control.json"))["candidate"]
print("shuffled", r)
sys.exit(bool(bad) or abs(r["mean"]) > 0.035)
PY
for q in "${@:-1}"; do python autoresearch/run_queue.py autoresearch/queue_$q.json $O >> $O/queue.txt 2>&1; done
stamp ALL_FINISHED
