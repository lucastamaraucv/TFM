# PLAN_AUDITORIA_FUGA_TIALIF_v1 — ¿el 87-94% de TIA-LIF viene de una fuga t+1?

Fecha: 2026-09-23 · Método científico (6 pasos) · Pre-registrado ANTES de correr.

## 1. Observación
- `btc_historico_diario/tia_lif_btc_model - copia.py` (2026-03-11), `apply_temporal_shift_snn` L151-175:
  canales 0-15 en la posición t reciben `s0[t+1]` (embedding del día siguiente). Activo desde Run64.
- Etiqueta (L1531): `y[t] = 1 si ret_1d[t+1] > 0`. La entrada de la posición t+1 ES `ret_1d[t+1]`.
  → la respuesta entra por la entrada en todas las posiciones salvo la última.
- `val_acc` (L2361) promedia TODAS las posiciones de la ventana (`yb_long.numel()`), no solo la última
  (= la única predicción real de mañana).
- Runs récord: 75 (2026-03-10, 92.5%), 83 (2026-03-12, 93.9%), 138 (2026-03-18, 91.5%).
- Predicciones reales guardadas en `epoch_predictions` (día siguiente): 423 CORRECT / 966 = 43.8%.
- Versión final `tia_lif_btc_model.py` (2026-04-06): SIN el shift al futuro; ningún run registrado en la DB
  (último run = 151, 2026-03-23) → su rendimiento NO está medido.

## 2. Pregunta
¿La accuracy alta de TIA-LIF es predicción real de mañana o lectura del canal t+1?

## 3. Hipótesis (falsable)
H1: con fuga, `acc_todas` ≫ `acc_ultima`, y `acc_ultima` ≈ clase mayoritaria (±3 pp).
H1': sin fuga (versión final 2026-04-06), `acc_todas` ≈ `acc_ultima` ≈ mayoría.
Refuta H1 si: `acc_ultima` ≥ mayoría + 5 pp en cualquiera de las dos corridas, sostenido en ep 11-15.

## 4. Diseño
Config récord (Run83): `--task classification --seq-len 128 --d-model 128 --lr 0.0005 --batch-size 32`,
15 épocas, GPU por defecto, CSV `btc_usd_daily_history.csv` (end-date 2026-02-24), sin escribir en la DB histórica.
- A: `_audit_fuga_tialif_ultima.py` = versión final 2026-04-06 + métrica por posición.
- B: `_audit_fuga_tialif.py` = versión 2026-03-11 con fuga (`AUDIT_SHIFT_FUTURE=1`) + métrica por posición.
Métrica nueva por época: `[AUDIT] acc_todas / acc_ultima / acc_resto / mayoria_ultima` (n_ultima ventanas val).
Limitación: sin semilla fija (el código no la tiene); 1 corrida por brazo.

## 5. Análisis
Promedio ep 11-15 de acc_ultima vs mayoria_ultima (binomial), y acc_todas vs acc_ultima en cada brazo.

### Resultados (2026-09-23/24)

Nota de diseño: la auditoría de la versión final reveló 3 vías de fuga más (g_t por Linear sobre el eje T, lectura de las
últimas 10 posiciones difundida, atajo x_last difundido) y normalización con stats de toda la serie. El brazo A original
se detuvo en ep4 y se reemplazó por **A2** = versión final corregida (`_audit_tialif_sinfuga.py`; causalidad verificada
por `test_causalidad_tialif.py`: 0.12 → 0.000; última posición idéntica con mismos pesos, dif 6e-8).

| Brazo | acc_todas ep11-15 | acc_resto | **acc_ultima (mañana)** | mayoría | veredicto última |
|---|---|---|---|---|---|
| A2 sin fuga (2026-04-06 corregida) | 0.564 | 0.564 | **0.544** | 0.602 | PEOR que la constante (p=0.0003) |
| B con fuga (2026-03-11, shift t+1) | **0.894** | **0.897** | **0.594** | 0.593 | = constante (p≈0.5) |

- B: el "salto" aparece en ep6-7 (0.58 → 0.70 → 0.89) SOLO en las posiciones que ven t+1; la última posición
  no cambia (0.51-0.61 en todas las épocas).
- A2: CE de val 0.69-0.70 > constante 0.673 mientras la CE de train baja 0.688 → 0.641 → sobreajuste.
- Etiqueta de TIA-LIF = ret > media (+0.41%/día), no ret > 0: no comparable directo con la dirección de MDHS.

## 6. Conclusión
**H1 CONFIRMADA.** El 87-94% histórico de TIA-LIF es producto de la fuga t+1 del TS-SNN aplicado sobre el eje de días
(en el paper el shift es sobre timesteps de simulación, sin fuga). En la única predicción real de mañana, TIA-LIF
con fuga empata con decir siempre DOWN y sin fuga es peor. Su ingeniería de atención (Grupo A de
PLAN_INGENIERIA_TIALIF_ATENCION_v1) sigue siendo válida como mecánica; su capacidad predictiva no está demostrada.
Seguimiento: PLAN_TIALIF_SINFUGA_MEJORA_v1 (rama experiment/tialif-sinfuga-v1).
