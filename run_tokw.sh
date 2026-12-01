#!/usr/bin/env bash
# Calibración con peso por token ||g_t||^2 (token_weights.py) en Q sola, el tubo y el tubo con su intervalo,
# OPT-125M, 3.0 y 3.5, semillas 42 y 0. Bases: Q admmH g128 γ0.0, tubo r16 a0.7 val, tubo refit. Retoma solo.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
for s in 42 0; do
  $PY -u test_shift.py --seed $s --only \
    "tubo admmH kfac 3.0 g256 tokw" "Q admmH kfac 3.0 g128 tokw" "tubo admmH kfac 3.0 g256 refit tokw" \
    "tubo admmH kfac 3.5 g256 tokw" "Q admmH kfac 3.5 g128 tokw" "tubo admmH kfac 3.5 g256 refit tokw"
done
echo "TOKW TERMINADO"
