# Compresión conjunta Q + L + S

Código y resultados de la tesis de Licenciatura en Ciencias de Datos (FCEyN, UBA) *Compresión de grandes modelos de lenguaje: cuantización, bajo rango y esparsidad*, de Mathías Rolando, dirigida por Martín Maas.

*Joint compression of LLM weights as quantization plus low rank plus sparse: the low-rank and sparse terms are chosen to make the residual easy to quantize, and the residual is quantized with an ADMM whose projection updates each group's scale and zero point.*

## Qué hay acá

Cada matriz de pesos se aproxima como `W ≈ Q + L + S`, con `Q` cuantizada por grupos, `L` de bajo rango con factores a 3 bits y `S` rala con valores a 4 bits. El método tiene dos pasos.

1. La descomposición por tubo elige `L` y `S`. Las dos minimizan un modelo del error de cuantizar `W - L - S`, formado por el ancho del intervalo de cada grupo y por lo que se sale de él.
2. Con `L` y `S` fijas y ya cuantizadas, un ADMM cuantiza `W - L - S`. La escala y el cero de cada grupo son variables de la proyección, y al final se reajustan en la métrica completa.

El error se mide en la métrica `H_w`, la hessiana de la capa pesada por el gradiente de la pérdida en cada token. En los comentarios del código y en algunos registros la métrica aparece con el nombre *vara*. Todas las comparaciones cobran a cada término su costo real en bits (escalas, factores de `L`, valores e índices de `S`).

| Archivo | Contenido |
| --- | --- |
| `tube.py` | La descomposición por tubo |
| `joint_q_free_scale.py` | El cuantizador del método: ADMM con escala y cero por grupo dentro de la proyección |
| `joint_admm.py` | La métrica por matriz (`Metric`) y el ADMM conjunto de `Q + L + S` |
| `engine.py` | Motor por matriz: hessiana, GPTQ con búsqueda de escala, ADMM-Q, bajo rango ponderado, componente rala y contabilidad de bits |
| `pipeline.py` | Compresión bloque por bloque del modelo y evaluación |
| `token_weights.py` | Pesos por token de la métrica `H_w` |
| `srr.py`, `awq_runner.py` | Rivales en el mismo protocolo |
| `sensitivities/` | Sensibilidades K-FAC por matriz y el script que las calcula |
| `vendor/` | GPTQ vendorizado y cómo obtener ADMM-Q y AWQ (ver `vendor/README.md`) |
| `results/` | JSON de todas las corridas y registros de las principales |

## Instalación

Los experimentos se corrieron en una GPU AMD Radeon RX 9060 XT de 16 GB con PyTorch 2.9.1 para ROCm 6.3. PyTorch para ROCm usa la misma interfaz que para CUDA, así que el código debería correr también en GPUs NVIDIA instalando el `torch` correspondiente.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

ADMM-Q y AWQ no se incluyen. Para usarlos hay que clonarlos en `external/` como indica `vendor/README.md`. Con OPT-1.3B en GPUs AMD hace falta `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`.

## Reproducir los resultados

Los scripts se corren desde la raíz del repositorio (`python <script>.py`, o con los `run_*.sh`, que usan el intérprete de `$PYTHON`). Cada uno escribe su resultado en `results/` con el mismo nombre, y los largos retoman solos si se interrumpen. El encabezado de cada script dice qué mide y con qué brazos.

| Resultado | Scripts |
| --- | --- |
| Activaciones atípicas y condicionamiento de `H` | `outlier_stats.py` |
| Mapa de bits por matriz | `sensitivities/extract_output_sensitivities.py`, `test_rd_alloc.py` |
| Aporte de cada componente por matriz | `compare_l.py`, `compare_s.py`, `compare_s_choice.py`, `tube_rank_s.py`, `compare_bits.py`, `compare_bits_x.py`, `test_spectrum.py`, `spectrum_method.py`, `intrinsic_pivots.py` |
| Variantes del ADMM que no funcionaron | `joint_diag.py`, `compare_qs.py`, `compare_qs_v3.py`, `compare_refit.py`, `compare_frozen.py` |
| El método por matriz, contra tubo + ADMM-H y cuantización pura | `compare_best.py` |
| El método en el modelo entero | `viab_best.py`, `eval_viab_best.py`, `cascade_q128.py`, `cascade_q192.py` |
| Rivales publicados | `rivals_cascade.py` |
| Métrica `H` contra `H_w`, y métrica de Kronecker | `cascade_h.py`, `cascade_best_h.py`, `joint_cascade.py` |
| Interacción entre matrices | `cascade_v3.py`, `fisher_v3.py`, `fisher_v3_val.py`, `diag_save.py`, `diag_swap.py`, `diag_ctx.py`, `diag_fisher_ctx.py`, `diag_gn_total.py`, `diag_select.py`, `diag_cross_split.py` |
| Reparto con cruces y corrección en orden | `alloc_cross_save.py`, `alloc_cross.py`, `alloc_cross_val.py`, `alloc_cross_more.py`, `cascade_cross.py`, `viab_ceiling.py`, `viab_seq.py` |
| Resultados anteriores con el tubo y ADMM-Q (codificación por entropía, SRR, C4 y KL, OPT-1.3B) | `test_shift.py` y los `run_*.sh` |

Cada resultado guarda la configuración, la semilla, las métricas y los bits por peso. El campo `git` identifica la versión del código en el repositorio de trabajo, que no está publicado, así que esos identificadores no aparecen en este historial. Los resultados con OPT-1.3B no forman parte de la tesis.

## Licencia

MIT, salvo `vendor/gptq`, que conserva su propia licencia.
