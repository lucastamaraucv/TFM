# Protocolo E2: completar semillas del banco sintético (16/12/2026)

Estado: escrito y registrado con suma de verificación ANTES de cualquier corrida de E2. Prueba EXPLORATORIA de consolidación, posterior a los resultados conocidos. No modifica la red de la tesis (15 redes y prueba de 200 000 filas congeladas), ni título, objetivos o hipótesis, ni archivos registrados. NO hay código nuevo de entrenamiento: se usan sin cambios `banco_escala.py entrenar` (celdas del banco) y `banco_escala_n.py entrenar` (curva de tamaño de muestra). Se añaden solo `e2.sh`, `e2_tanda.sh`, `e2_valida.py`, `e2_chequea.py` y `evalua_e2.py`.

## Pregunta
Las celdas de la red con atención que hoy tienen una sola semilla (o ninguna), y los controles de la curva de tamaño de muestra que tienen una sola semilla, ¿se comportan igual con tres semillas?

## Diseño (23 corridas nuevas)
- Red con atención, 4 000 pasos (128 000 ejemplos), semillas nuevas, mismas condiciones del banco (17 corridas):
  - posicional p=1,00: semillas 20269001, 20269002 y 20269003 (la celda no se había ejecutado en este banco; 3 corridas);
  - posicional p=0,50 (placebo), lejano p=1,00, repetitivo p=1,00, repetitivo p=0,50 (placebo), continuo2 p=1,00, mayoria5 p=1,00 y tramo11 p=1,00: semillas 20269002 y 20269003 (14 corridas; la semilla 20269001 ya existe).
- Curva de tamaño de muestra, red de control, tarea posicional, 12 500 pasos con cinco puntos de control: p=0,60, 0,55 y 0,52, semillas 20269002 y 20269003 (6 corridas; la 20269001 ya existe).
- Quedan FUERA de E2 (se declaran como límite): la red base y el control en las celdas de una sola semilla del banco (todas ≈0,50), y la paridad de dos posiciones.
- Hasta 8 corridas en paralelo, 1 hilo cada una. Cada corrida usa el mismo script, generador, lote, Adam 2e-3 y evaluación que las corridas ya existentes de su celda. Tiempos de referencia medidos antes: corrida de atención de 4 000 pasos, mediana de 27 min (n = 34, entre 12 y 125 min según la carga); corrida de control de 12 500 pasos, unos 38 min con 7 en paralelo.

## Reglas fijadas antes de ver resultados
- «Recupera» = acierto frente a la regla sin ruido ≥ 0,90. En la curva se cuentan los puntos de control con acierto ≥ 0,90.
- PREDICCIÓN FIJADA: (a) en las 6 celdas con señal (posicional p=1,00, lejano p=1,00, repetitivo p=1,00, continuo2 p=1,00, mayoria5 p=1,00 y tramo11 p=1,00) la red con atención recupera la regla en 3 de 3 semillas; (b) en las 2 celdas placebo (p=0,50) ninguna semilla llega a 0,90; (c) los controles de la curva no llegan a 0,90 en ninguna semilla ni punto de control.
- Veredicto: INCOMPLETO si falta o es inválida cualquiera de las 33 corridas utilizadas (las 23 nuevas y las 10 existentes: 7 celdas de la semilla 20269001 de atención y 3 controles de la curva) según `e2_valida.py` (metadatos, pasos, puntos de control, métricas finitas): no se emite veredicto. Si no: REFUTADA en el control o el placebo si algún placebo o control llega a 0,90 (se investiga antes de interpretar); REFUTADA en celdas con señal si alguna celda con señal queda por debajo de 3 de 3 (se informa el recuento de esa celda, sin descartar ni repetir semillas); si ocurren ambas, se informan las dos y se investiga primero el control; CONFIRMADA en los demás casos. Una corrida que falla se repite una vez con la misma semilla y se registra en `jobs.log`.
- Redacción fijada: CONFIRMADA: «Con tres semillas por celda, la red con atención recuperó la regla en todas las celdas con señal ejecutadas y no en los placebos, y los controles de la curva no la recuperaron». REFUTADA: se informa por celda lo observado, sin generalizar.
- Se reportan siempre todas las celdas y semillas, incluidos los resultados adversos.

## Límites declarados
Exploratorio y posterior a los resultados; tres semillas describen consistencia y no estiman potencia; la red base y el control siguen con una semilla en las celdas indicadas; se completa la condición posicional p=1,00, que no se había ejecutado en este banco, sin modificar ningún hiperparámetro.

## Archivos
`C:\tscmp\sintetico_15-12\`: `e2.sh`, `e2_tanda.sh` (`NP=8 bash e2_tanda.sh`; al terminar invoca el evaluador), `e2_valida.py`, `e2_chequea.py`, `evalua_e2.py` (escribe `anexo_16-12\resumen_e2.md`). Salidas en `C:\tscmp\out\banco_escala_15-12\` (celdas del banco) y `curva_n\` (curva). Sumas: `SUMAS_SHA256_E2.txt`.
