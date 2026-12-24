#!/bin/bash
# After the loop: build the confirm root, then score the named recipes on 2023 and 2024. usage: colab_confirm.sh ID...
cd "$(dirname "$0")/.." || exit 1
A=/content/ar; O=$A/out; export AR_ROOT=$A AR_CACHE=$A/cache PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONPATH=src
stamp() { echo "$(date +%H:%M:%S) $1" | tee -a $O/status.txt; }
if [ ! -f $A/confirm/processed/train_features.parquet ]; then
  python -W ignore autoresearch/colab_prep.py $A/full > $O/prep2.txt 2>&1 || { stamp PREP_FAILED; exit 1; }
  python autoresearch/make_roots.py $A/full $A confirm >> $O/roots.txt 2>&1 || { stamp ROOTS_FAILED; exit 1; }
  rm -rf $A/full                                   # no season after 2024 stays on the machine
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for id in "$@"; do
  python -W ignore autoresearch/confirm.py $O/$id.json --name $id > $O/confirm_$id.txt 2>&1 && stamp "CONFIRMED $id" || stamp "CONFIRM_FAILED $id"
done
cp autoresearch/confirm_log.tsv $O/
stamp CONFIRM_DONE
