# Registro de la prueba de RG en tres periodos (23/12/2026)
| Fin | Corte | Red | Semilla | Épocas | Tasa | Parámetros | AUC | Min |
|---|---|---|---|---|---|---|---|---|
| 23/12 21:11 | c1 | RG-S | 201 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 13.3 |
| 23/12 21:13 | c1 | RG-Sp | 201 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 16.0 |
| 23/12 21:23 | c1 | RG | 201 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 25.7 |
| 23/12 21:33 | c2 | RG-Sp | 201 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 19.1 |
| 23/12 21:38 | c2 | RG | 201 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 26.7 |
| 23/12 21:41 | c2 | RG-S | 201 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 17.5 |
| 23/12 21:59 | c3 | RG-Sp | 201 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 20.7 |
| 23/12 21:59 | c3 | RG-S | 201 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 17.6 |
| 23/12 22:04 | c3 | RG | 201 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 30.5 |
| 23/12 22:27 | c1 | RG-Sp | 202 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 27.8 |
| 23/12 22:28 | c1 | RG-S | 202 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 22.9 |
| 23/12 22:36 | c1 | RG | 202 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 36.6 |
| 23/12 22:49 | c2 | RG-Sp | 202 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 20.7 |
| 23/12 22:53 | c2 | RG-S | 202 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 16.8 |
| 23/12 22:54 | c2 | RG | 202 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 26.3 |
| 23/12 23:15 | c3 | RG-S | 202 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 20.3 |
| 23/12 23:18 | c3 | RG-Sp | 202 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 24.5 |
| 23/12 23:19 | c3 | RG | 202 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 29.9 |
| 23/12 23:36 | c1 | RG-S | 203 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 16.1 |
| 23/12 23:39 | c1 | RG-Sp | 203 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 20.3 |
| 23/12 23:40 | c1 | RG | 203 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 24.5 |
| 23/12 23:57 | c2 | RG-S | 203 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 16.6 |
| 24/12 00:00 | c2 | RG-Sp | 203 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 19.9 |
| 24/12 00:05 | c2 | RG | 203 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 28.2 |
| 24/12 00:19 | c3 | RG-Sp | 203 | 60 | 0.002 | 57803 | corte final, sin AUC aquí | 19.1 |
| 24/12 00:20 | c3 | RG-S | 203 | 60 | 0.002 | 38945 | corte final, sin AUC aquí | 14.7 |
| 24/12 00:22 | c3 | RG | 203 | 60 | 0.002 | 57819 | corte final, sin AUC aquí | 24.3 |

## Corrección técnica de la etapa 2 (24/12/2026, 01:45 de Perú)
`tabulares_corte.py` se detenía antes de leer datos. La comprobación «los días de entrenamiento van antes que los de evaluación» usaba `.max()` sobre textos, que numpy no admite. Ahora toma el máximo y el mínimo con las funciones de Python. Es la misma comprobación: 31/07 < 02/08, 31/08 < 02/09 y 30/09 < 02/10. No cambia modelos, filas, semillas ni ajustes. No existía ningún resultado de la etapa 2. La versión anterior queda en `tabulares_corte_v1.py.txt` y las huellas nuevas, en `SHA256SUMS_ETAPA2_v2.txt`. La etapa 1 ya se conocía cuando se hizo esta corrección.

24/12/2026 10:21. La etapa 2 se detuvo por falta de memoria en la laptop con tres GRU en marcha (semilla 201, época 45 de 60). No llegaron a guardar pesos ni resultados. Se repiten desde cero, con el mismo código, la misma semilla y los mismos 5 hilos, de uno en uno (`C:\tscmp\h3work\etapa2_b.sh`). Los modelos sin red ya estaban terminados.
| 24/12 10:35 | c1 | GRU2eg | 201 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 13.3 |
| 24/12 10:51 | c2 | GRU2eg | 201 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 15.4 |
| 24/12 11:06 | c3 | GRU2eg | 201 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 14.7 |
| 24/12 11:22 | c1 | GRU2eg | 202 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 15.9 |
| 24/12 11:38 | c2 | GRU2eg | 202 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 15.4 |
| 24/12 13:51 | c3 | GRU2eg | 202 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 133.1 |
| 24/12 14:05 | c1 | GRU2eg | 203 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 13.9 |

24/12/2026 14:16. Análisis añadido, aparte y sin entrenar nada: comité de tres RG menos comité de tres GRU2eg en los mismos 84 días. Regla y programa fijados en `C:\tscmp\ext_comites84\` antes de conocer la etapa 2.
| 24/12 14:20 | c2 | GRU2eg | 203 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 14.7 |
| 24/12 14:37 | c3 | GRU2eg | 203 | 60 | 0.002 | 38121 | corte final, sin AUC aquí | 16.6 |
