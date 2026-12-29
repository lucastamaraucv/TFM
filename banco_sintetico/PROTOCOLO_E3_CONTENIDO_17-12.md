# Protocolo E3: LSTM y GRU en la tarea de contenido del banco del 05/12 (17/12/2026)

Estado: escrito y registrado con suma de verificación ANTES de cualquier corrida de E3. Prueba EXPLORATORIA, posterior a los resultados conocidos del banco del 05/12 (donde la red con atención alcanzó 1,000 en contenido con las tres semillas y la base y el control ≈ 0,50; LSTM y GRU nunca se habían probado en esa tarea). No modifica la red de la tesis (15 redes y prueba de 200 000 filas congeladas), ni título, objetivos o hipótesis, ni archivos registrados. Todo el código es nuevo (`banco_e3.py`, `e3_valida.py`, `e3_chequea.py`, `e3.sh`, `e3_tanda.sh`, `evalua_e3.py`); importa `banco.py` (05/12) y `banco_escala_o2.py` sin cambios.

## Pregunta
En la tarea de memoria asociativa por contenido (8 pares de clave y valor en posiciones aleatorias; la última posición consulta una clave), ¿recuperan la regla el LSTM y el GRU con el mismo presupuesto con que la recuperó la red con atención?

## Diseño (12 corridas)
- Redes: `lstm` (1 capa, 48 unidades, 11 569 parámetros) y `gru` (lineal 10→42 + ReLU + GRU de 42, 11 341 parámetros), las de `banco_escala_o2.py`, leídas en el último paso.
- Tareas: `contenido` (la pregunta) y `ultimo` (CONTROL POSITIVO: basta el último instante; sirve para comprobar que el procedimiento permite a estas redes aprender).
- Semillas: 20261022, 20262022 y 20263022 (las del banco del 05/12). Total: 2 redes × 2 tareas × 3 semillas = 12 corridas, 1 hilo cada una.
- Mismo generador (`banco.GEN`), supervisión solo en la última posición, 4 000 pasos de 32 ejemplos (128 000 ejemplos), Adam 2e-3, recorte 0,5 y evaluación de 2 000 ejemplos nuevos (semilla + 777) que las redes espigantes de ese banco. Resultados de referencia SIN reentrenar: `C:\tscmp\out\banco_memoria_sintetico\` (atención, base y control, contenido y último).
- Tiempos de referencia medidos antes: LSTM ≈ 1 min y GRU ≈ 2 min por corrida de 4 000 pasos.

## Reglas fijadas antes de ver resultados
- «Recupera» = acierto de la última posición ≥ 0,90 (como el banco escalable). Se informan también los aciertos por semilla.
- PREDICCIÓN FIJADA: (a) ni el LSTM ni el GRU llegan a 3 de 3 semillas en `contenido`; (b) ambos llegan a 3 de 3 en `ultimo` (control positivo).
- Veredicto: INCOMPLETO si falta o es inválida alguna de las 12 corridas (metadatos, pasos, parámetros esperados o acierto no finito, según `e3_valida.py`): no se emite veredicto. CONTROL POSITIVO NO CUMPLIDO si el LSTM o el GRU no llega a 3 de 3 en `ultimo`: no se interpreta `contenido` y se investiga el procedimiento. Si no: REFUTADA si al menos una red llega a 3 de 3 en `contenido`; CONFIRMADA si ninguna llega. Cada corrida admite como máximo dos intentos en total con la misma semilla, aunque se relance la tanda (cada intento se registra en `jobs.log` antes de entrenar, como INICIO_E3); si ya existe una salida válida no se vuelve a entrenar; un resultado inválido no se guarda (el validador exige también una pérdida final finita). No se lanzan tandas simultáneas.
- Redacción fijada: CONFIRMADA: «En la tarea de contenido, ni el LSTM ni el GRU alcanzaron recuperación en 3 de 3 semillas con el presupuesto del banco, mientras que la red con atención sí». REFUTADA: «Con el presupuesto del banco, al menos una red recurrente alcanzó recuperación en 3 de 3 semillas en la tarea de contenido, por lo que ambas redes cumplen el criterio de recuperación en las tres semillas en esa tarea (superar el mismo umbral no demuestra equivalencia de rendimiento)». En ambos casos se informan las recuperaciones parciales.

## Límites declarados
Exploratorio y posterior a los resultados; tres semillas describen consistencia y no estiman potencia; un solo presupuesto (4 000 pasos) y una sola tasa de aprendizaje, sin ajuste de hiperparámetros del LSTM ni del GRU (en E1 el GRU mejoró en algunas tareas al ampliar los pasos, así que un resultado negativo aquí no excluye que más entrenamiento cambie el resultado); evaluación de 2 000 ejemplos (error típico ≈ 0,01); la tarea favorece a la atención por construcción.

## Archivos
`C:\tscmp\sintetico_15-12\`: `banco_e3.py`, `e3_valida.py`, `e3_chequea.py`, `e3.sh`, `e3_tanda.sh` (`NP=6 bash e3_tanda.sh`; al terminar invoca el evaluador), `evalua_e3.py` (escribe `anexo_16-12\resumen_e3.md`). Salidas: `C:\tscmp\out\banco_memoria_sintetico\e3\`. Sumas: `SUMAS_SHA256_E3.txt`.
