| red | tarea | semilla 1 | semilla 2 | semilla 3 | recuperan (≥ 0,90) |
|---|---|---:|---:|---:|---:|
| lstm | contenido | 0.5025 | 0.6425 | 0.6395 | 0 de 3 |
| lstm | ultimo | 1.0000 | 1.0000 | 1.0000 | 3 de 3 |
| gru | contenido | 0.6435 | 0.6410 | 0.6495 | 0 de 3 |
| gru | ultimo | 1.0000 | 1.0000 | 1.0000 | 3 de 3 |

Referencia (banco del 05/12, redes espigantes, mismas semillas y evaluación; no se vuelven a entrenar):

| red | contenido (semillas 1-3) | último instante (semillas 1-3) |
|---|---|---|
| atencion | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| base | 0.5025 / 0.4905 / 0.4940 | 1.0000 / 1.0000 / 1.0000 |
| control | 0.5025 / 0.4905 / 0.4940 | 1.0000 / 1.0000 / 1.0000 |

**Veredicto fijado de antemano: CONFIRMADA (ninguna red recurrente alcanza recuperación en 3 de 3 semillas en contenido y ambas cumplen el control positivo en el último instante).** Recuperaciones parciales en contenido: LSTM 0 de 3, GRU 0 de 3.
