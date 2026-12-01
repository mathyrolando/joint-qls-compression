"""Modo determinista de PyTorch para todo lo que corre en este repositorio.

La optimización de L del tubo (Adam sobre U y V) no repetía entre corridas idénticas en GPU: misma semilla y misma
H_w daban objetivos de Q 7-19% distintos y PPL val con desvío 0.25 (nondet_check.py, results/nondet_check_*.json).
Con los algoritmos deterministas repite bit a bit, también entre procesos, sin costo de tiempo medible.
LAB_NONDET=1 lo apaga (solo para reproducir el comportamiento anterior).
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

DETERMINISTIC = os.environ.get("LAB_NONDET") != "1"
if DETERMINISTIC:
    torch.use_deterministic_algorithms(True, warn_only=True)
