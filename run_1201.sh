#!/bin/bash
cd "$(dirname "$0")"
PY=${PYTHON:-python}
LOG=results/run_1201.log
step() {
  local name=$1 out=$2; shift 2
  for try in 1 2 3; do
    echo "$(date '+%F %T') inicio $name intento $try" >> $LOG
    $PY -u "$@" >> "$out" 2>&1 && { echo "$(date '+%F %T') ok $name" >> $LOG; return 0; }
    echo "$(date '+%F %T') error $name intento $try (código $?)" >> $LOG
    sleep 60
  done
  echo "$(date '+%F %T') FALLÓ $name" >> $LOG
}
step compare_s results/compare_s_s42.out compare_s.py --seed 42
step cascade_best_h results/cascade_best_h_b3.0_s42.out cascade_best_h.py
echo "$(date '+%F %T') fin de la cola" >> $LOG
