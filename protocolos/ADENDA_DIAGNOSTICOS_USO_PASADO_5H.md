# Adenda exploratoria: diagnósticos de uso del pasado largo en A con 5 h — 02/12/2026

Registrada **antes de ver la variante `sin`** y **antes de abrir los días de puntuación** (Codex, ronda 19). Ya se habían visto las curvas de parada de `con` (épocas 1-7), solo como seguimiento. **Fuera de la regla sellada** del diseño (`DISENO_HIBRIDO_VENTANA_LARGA_5H.md`); sin umbrales de decisión; se informa todo.

## Modelo y filas
- Modelo: A `con` (K = 60, T = 92) en su punto de control elegido por BCE de parada (`out\hibrido5h\A_con_s20261022_K60\`), sin reentrenar.
- Filas: las de **puntuación** congeladas (`filas_puntuacion.npy`, SHA en el manifiesto), cuando se abran en el resumen; IC95 pareado por días, 2 000 réplicas, semilla 20261029 (réplicas sin las dos clases se descartan y se cuentan).

## Diagnósticos
1. **Masa de atención sobre los 60 bloques largos.** Peso total que la última posición fina asigna a las posiciones largas, por cabeza (media y percentiles 10/50/90 sobre las filas), junto a la masa esperada con pesos uniformes sobre las posiciones válidas (60/92 ≈ 0,652 para la última fila). Se informan también las demás filas finas si alimentan la lectura.
2. **Anular los valores largos en inferencia.** Los 10 valores largos escalados a cero; indicador y cobertura reales (la misma manipulación que la variante `sin`, aplicada a la red entrenada con valores reales). ΔAUC = AUC(intervenida) − AUC(original) con IC pareado. Limitación: entrada fuera de la distribución de entrenamiento; mide sensibilidad, no aporte entrenado (eso es `con − sin`).
3. **Sustituir por los de 24 h antes.** Valores largos **y cobertura** de exactamente 24 h de reloj antes (la misma entrada que la variante `rezag`); filas comunes. ΔAUC con IC pareado. Una caída es compatible con dependencia del contenido reciente y también con una combinación atípica de pasado y presente.

## Interpretación permitida
Describen si y cuánto **usa** A el pasado largo. No atribuyen la mejora a la **ponderación aprendida** (requiere el control de media causal fija entrenada).
