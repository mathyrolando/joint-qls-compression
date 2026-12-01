#!/bin/bash
# Cola de la noche del 2026-11-30, en orden y una por vez (un proceso de GPU a la vez).
# Cada paso se reintenta hasta 3 veces si sale con error (los scripts retoman desde lo ya guardado:
# viab_best por brazo, cascade_q128 por bloque, compare_best por ancho). Si un paso agota los reintentos,
# se anota y la cola sigue con el siguiente.
cd "$(dirname "$0")"
# Sin TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL: con esa variable la atención eficiente no soporta jvp (vía B). Solo hace falta con OPT-1.3B.
PY=${PYTHON:-python}
LOG=results/run_noche_1130.log
step() {  # step <nombre> <archivo .out> <args...>
  local name=$1 out=$2; shift 2
  for try in 1 2 3; do
    echo "$(date '+%F %T') inicio $name intento $try" >> $LOG
    $PY -u "$@" >> "$out" 2>&1 && { echo "$(date '+%F %T') ok $name" >> $LOG; return 0; }
    echo "$(date '+%F %T') error $name intento $try (código $?)" >> $LOG
    sleep 60
  done
  echo "$(date '+%F %T') FALLÓ $name" >> $LOG
}
step viab_best results/viab_best_b3.0_s42.out viab_best.py
step cascade_q128 results/cascade_q128_b3.0_s42.out cascade_q128.py --k 1 --arms q128
step compare_best_s42 results/compare_best_s42.out compare_best.py --seed 42
step compare_best_s0 results/compare_best_s0.out compare_best.py --seed 0
echo "$(date '+%F %T') fin de la cola" >> $LOG
