#!/usr/bin/env bash
# Tubo con Q sobre el intervalo del tubo reoptimizado (grid="tube_refit"), OPT-125M, 3.0 y 3.5, semillas 42, 0 y 1.
# Base para comparar: "tubo admmH kfac B g256 r16 a0.7 val" (misma configuración, 3 semillas). Retoma solo.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
for s in 42 0 1; do
  $PY -u test_shift.py --seed $s --only "tubo admmH kfac 3.0 g256 refit" "tubo admmH kfac 3.5 g256 refit"
done
echo "REFIT TERMINADO"
