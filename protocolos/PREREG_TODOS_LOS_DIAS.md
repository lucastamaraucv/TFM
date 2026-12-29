# Protocolo del análisis con todos los días válidos (registrado el 30/11/2026, ANTES de entrenar y de puntuar la prueba)

**Motivo.** El tutor preguntó por qué, de 320 días de calendario, el análisis principal usa 146. El motivo de usar solo un día de cada dos no consta en la documentación del proyecto. Este análisis repite la comparación entre la red con atención (A), TS-LIF base (S) y el control de capacidad (Sp) con todos los días válidos. Es un análisis histórico y descriptivo de sensibilidad; no sustituye a los contrastes anteriores y no tiene umbral de decisión.

**Días.** 291 días válidos (146 del panel principal + 145 intercalados); 29 siguen excluidos por el defecto del fichero del libro de órdenes. Los tramos se definen por fecha, con los mismos cortes de la comparación histórica, y los días de cada tramo se ordenan cronológicamente:
| Tramo | Fechas | Días (pares + intercalados) | Filas elegibles |
|---|---|---:|---:|
| Entrenamiento | 16/05/2023 a 10/12/2023 | 204 (102 + 102) | 4 035 089 |
| Embargo | 14/01/2024 (el 11/12/2023 ya está excluido por el defecto) | 1 | — |
| Validación | 12/12/2023 a 13/01/2024 | 28 (15 + 13) | 861 700 |
| Prueba | 15/01/2024 a 30/03/2024 | 58 (29 + 29) | 2 190 986 |
Fuente: manifiesto.json. Las filas de frontera duplicadas (el segundo 24:00 de un día es el 00:00 del siguiente) se resuelven conservando la fila de su propio día.

**Redes.** A, S y Sp con la semilla 20261022 y la tubería de la comparación histórica: escalado ajustado solo con el entrenamiento y recorte a ±10; 8 192 filas fijas de validación (sorteo con la semilla de la configuración); 24 576 ventanas por época; mínimo 24 épocas, paciencia 10, tope 80; época elegida por la BCE de validación mínima; mismo orden de ventanas para las tres redes. Código: todos_los_dias.py (modo entrenar, reanudable).

**Prueba.** 200 000 filas elegibles de los 58 días, sorteo reproducible (semilla 20261201, orden ascendente), idénticas para las tres redes. No se puntúa ninguna prueba antes de terminar las tres redes (el modo evaluar se niega si falta alguna).

**Análisis fijado (no se cambia tras ver resultados).** AUC por red; diferencias A − S y A − Sp con IC95 por bootstrap pareado por días (10 000 réplicas, semilla 20261201) y, como sensibilidad, por bloques de 7 días de calendario; AUC y diferencias por separado en las filas de días del panel principal y en las de días intercalados. Se muestran junto a la comparación histórica con reentrenamiento y al walk-forward. Descriptivo: sin umbral ni decisión.

**Limitaciones declaradas.** Una semilla por red: describe sensibilidad al ampliar los datos y no estabilidad entre semillas. Los días consecutivos están correlacionados; el bootstrap por días y por bloques de 7 días lo trata solo en parte. Los días del panel principal de la prueba ya se habían consultado con análisis anteriores. Las redes nuevas ven más datos de entrenamiento y validación, de modo que la comparación con la comparación histórica mezcla ese efecto con el del nuevo conjunto de prueba.

**Contingencia.** Si el entrenamiento se corta, se reanuda desde el punto de control de la última época; no se cambian reglas. Si faltan filas elegibles, se usan todas las disponibles y se declara.

---
## Enmienda 1 (30/11/2026, antes de entrenar la segunda semilla y de puntuar cualquier prueba)
Por indicación del plan acordado con Codex, el análisis con todos los días pasa a ser el análisis PRINCIPAL y se amplía de una a **cinco semillas** por red (20261022, 20262022, 20263022, 20264022 y 20265022; las mismas que en la comparación histórica con reentrenamiento), con el orden semilla por semilla (A, S, Sp de la primera semilla; después de la segunda; etc.) para tener antes una primera terna completa. Se mantienen sin cambios los tramos, el protocolo de entrenamiento, el sorteo de 200 000 filas de prueba, los contrastes y el remuestreo. Resultado: AUC por red y semilla, AUC del ensamble (promedio de probabilidades por fila de las cinco semillas), diferencias A − S y A − Sp del ensamble con IC95 por días y por bloques de 7 días, y número de semillas favorables. La prueba solo se puntúa con las quince redes cerradas. Los análisis con días alternos (comparación histórica con reentrenamiento, evaluación en días intercalados y el walk-forward de días alternos) se conservan como sensibilidad. El evaluador ya no puntúa una sola semilla salvo que se pida explícitamente y se declare como preliminar.
