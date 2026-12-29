# Protocolo E1: presupuesto de entrenamiento de LSTM y GRU en el banco sintético (16/12/2026)

Estado: escrito y registrado con suma de verificación ANTES de cualquier corrida de E1. Prueba EXPLORATORIA, posterior a los resultados conocidos del banco (la tabla maestra ya muestra que LSTM y GRU no recuperaron estas condiciones con 4 000 pasos). No modifica la red de la tesis (15 redes y prueba de 200 000 filas congeladas), ni título, objetivos o hipótesis, ni archivos registrados. Todo el código es nuevo (`banco_e1.py`, `e1.sh`, `e1_tanda.sh`, `evalua_e1.py`); importa `banco_escala.py` y `banco_escala_o2.py` sin cambios.

## Pregunta
¿Basta ampliar el entrenamiento de 4 000 a 12 500 pasos para que alguna red recurrente (LSTM o GRU) alcance recuperación en 3 de 3 semillas en alguna de las condiciones seleccionadas, donde con 4 000 pasos la red con atención recuperó 3 de 3 y el LSTM y el GRU 0 de 3? Las condiciones se eligieron conociendo el resultado de 4 000 pasos: sesgo de selección declarado.

## Diseño
- Redes: `lstm` (1 capa, 48 unidades, 11 569 parámetros) y `gru` (lineal 10→42 + ReLU + GRU de 42, 11 341 parámetros), exactamente las de `banco_escala_o2.py`.
- Condiciones (12 celdas): para cada red, posicional p=0,80, posicional p=0,65, lejano p=0,80, repetitivo p=0,80, continuo2 p=0,80 y mayoria5 p=0,80.
- Semillas: 20269001, 20269002, 20269003 (las mismas de las corridas originales). Total: 2 redes × 6 condiciones × 3 semillas = 36 corridas.
- Único cambio respecto de las corridas originales: se entrena hasta 12 500 pasos (400 000 ejemplos; 3,125 veces el presupuesto original) en lugar de 4 000. Generador, lote 32, Adam con tasa 2e-3, recorte 0,5, evaluación de 20 000 ejemplos (semilla + 777) y criterio de recuperación no cambian. NO se barren tasas de aprendizaje ni otros hiperparámetros.
- Se evalúa en la misma corrida a los 4 000 pasos (control de identidad frente a las corridas originales de `o2\`) y a los 12 500 pasos. Entrenamiento en línea sin programa de tasa de aprendizaje: el entrenamiento hasta 4 000 pasos coincide con el de las corridas originales.
- Cómputo medido el 16/12 con corridas de descarte (8 en paralelo, semillas 9900x): LSTM 1 min 40 s y GRU 3 min 24 s por corrida de 12 500 pasos.

## Reglas fijadas antes de ver resultados
- «Recupera» = acierto frente a la regla sin ruido ≥ 0,90 (igual que el banco). Cada celda se resume como «k de 3» semillas que recuperan a 12 500 pasos.
- PREDICCIÓN FIJADA: ninguna de las 12 celdas llega a 3 de 3 a los 12 500 pasos. Motivo: no hay evidencia previa de que más pasos basten; a 4 000 pasos todas las celdas estaban en 0 de 3 con aciertos de 0,49 a 0,63.
- Veredicto: INCOMPLETO si falta alguna de las 36 corridas, alguna es inválida (metadatos, puntos, N o métricas no válidos, según `e1_valida.py`) o no se cumple el control de identidad (las 36 corridas de referencia de `o2` válidas y diferencia máxima de acierto a 4 000 pasos menor que 1e-9): en ese caso no se emite veredicto y se investiga. Si no, REFUTADA si al menos una celda llega a 3 de 3 a 12 500 pasos y CONFIRMADA si ninguna llega. Una corrida que falla se repite una vez con la misma semilla y se registra en `jobs.log`; un JSON existente inválido se vuelve a generar y un resultado inválido no se guarda. No se descarta ningún resultado.
- Se reportan siempre: acierto por semilla a 4 000 y a 12 500 pasos, número de celdas con recuperación parcial (1 o 2 de 3) y el control de identidad. El veredicto usa solo los 12 500 pasos.
- Redacción fijada según el resultado (para no elegirla después):
  - REFUTADA: «Al ampliar el entrenamiento a 12 500 pasos, al menos una celda recurrente alcanzó recuperación en 3 de 3 semillas».
  - CONFIRMADA: «Ninguna celda recurrente alcanzó recuperación en 3 de 3 semillas a 12 500 pasos». Se acompaña siempre del recuento de celdas con recuperación parcial (1 o 2 de 3), que podría mostrar una mejora aunque la predicción se confirme.
  - INCOMPLETO: «No se emite veredicto por falta de resultados válidos o de verificación del control de identidad».
  - En todos los casos: tres semillas, un solo valor de tasa de aprendizaje y un presupuesto distinto del original; no establece equivalencia ni superioridad generales.

## Límites declarados
Exploratorio y posterior a los resultados; tres semillas describen consistencia y no estiman potencia; un único valor de tasa de aprendizaje (2e-3) y un único presupuesto adicional (12 500 pasos): no explora si otro ajuste cambiaría el resultado; ninguna celda de este protocolo se elige después. Se publican las 36 corridas.

## Archivos
`C:\tscmp\sintetico_15-12\`: `banco_e1.py`, `e1_valida.py`, `e1.sh`, `e1_tanda.sh` (`NP=8 bash e1_tanda.sh`), `evalua_e1.py` (escribe `anexo_16-12\resumen_e1.md`). Salidas: `C:\tscmp\out\banco_escala_15-12\e1\`. Sumas: `SUMAS_SHA256_E1.txt`.
