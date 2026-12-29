# Protocolo: árboles de gradiente, LSTM y GRU en las 200 000 filas de la prueba ampliada

Fecha de redacción: 14 de diciembre de 2026, antes de entrenar y de puntuar la prueba con estos modelos.
Responsable: Lucas Ivan Tamara Trejo.

## 1. Por qué se hace
El tutor preguntó por qué los árboles de gradiente, el LSTM y el GRU solo se evaluaron en las 8 192 filas de validación, que además sirvieron para elegir la época, y no en las 200 000 filas de la prueba ampliada con las mismas condiciones que la red con atención (A), la red base (S) y el control (Sp). Este protocolo fija cómo se contesta esa pregunta antes de ver ningún resultado.

## 2. Lo que ya se conoce antes de empezar (declarado)
- En la prueba ampliada (200 000 filas, cinco semillas): A 0,81908; S 0,81285; Sp 0,81879; regla del desequilibrio del libro 0,80240; ExtraTrees 0,81749 (Tabla 12 de la memoria).
- En las 8 192 filas de validación de la comparación inicial: árboles de profundidad 4 con 0,8548, de profundidad 6 con 0,8560, LSTM con 0,8562 y GRU con 0,8560 (Tabla 13).
- Esos resultados de validación son los que motivan este experimento. El experimento es exploratorio frente al protocolo registrado el 30/11/2026, que no incluía a estos comparadores en la prueba.

## 3. Datos y filas (idénticos a los de A, S y Sp)
- Panel de todos los días válidos y mismos cortes de fecha: entrenamiento hasta el 10/12/2023, validación del 12/12/2023 al 13/01/2024 y prueba desde el 15/01/2024.
- Ventana de 32 segundos, diez rasgos, etiqueta igual a la de las redes, escalado ajustado solo con el entrenamiento y recorte a ±10.
- Las 8 192 filas de validación son las de A (el programa comprueba que coinciden).
- Las 200 000 filas de prueba son las de la semilla de muestreo 20261201 (el programa comprueba que coinciden con las del ensamble de A guardado).

## 4. Modelos que entran y modelos que no
Entran: árboles de gradiente de profundidad 4 y de profundidad 6, LSTM y GRU.
No entran: TCN, DeepLOB adaptado e iTransformer, porque el tutor no los pidió. La memoria dirá que no se evaluaron en prueba. ExtraTrees y la regla del desequilibrio ya tienen sus resultados en la Tabla 12 y no se repiten.

## 5. Cómo se entrena cada modelo
- Árboles: `HistGradientBoostingClassifier` sobre los diez rasgos del segundo actual, con todas las filas elegibles del entrenamiento. Profundidad 4: 150 iteraciones, tasa de aprendizaje 0,1. Profundidad 6: 300 iteraciones, tasa 0,1. Sin parada anticipada, `random_state = 20261209`. Este modelo no tiene muestreo aleatorio de filas, así que da el mismo resultado con cualquier semilla y se entrena una sola vez por profundidad.
- LSTM y GRU: la receta de los comparadores del 02/12/2026 (misma arquitectura: LSTM de una capa con 48 unidades y GRU según `comparadores.py`; AdamW de la receta común; lotes de 128 ventanas; 24 576 ventanas por época; mínimo 24 y máximo 80 épocas; paciencia 10 con mejora material de 0,0001; se conservan los pesos de la época con menor entropía cruzada en las 8 192 filas de validación). Cinco semillas, las mismas que A: 20261022, 20262022, 20263022, 20264022 y 20265022. Cada semilla usa el mismo orden de ventanas que la red A con esa semilla.
- No se ajusta ningún hiperparámetro. Si un entrenamiento falla, se repite con la misma configuración y se anota.

## 6. Cómo se puntúa la prueba
- Se puntúa una sola vez, con los pesos y el escalado ya fijados, después de terminar todos los entrenamientos.
- El ensamble de LSTM y de GRU promedia las cinco probabilidades por fila, igual que A.
- Se informa el AUC de cada comparador, el AUC de cada semilla de LSTM y GRU, y la diferencia pareada Δ = AUC(A, ensamble) − AUC(comparador) en las mismas filas.
- Intervalos del 95 % por percentiles con 10 000 remuestreos de días completos (semilla 20261201) y, como sensibilidad, con bloques de siete días de calendario.

## 7. Cómo se lee el resultado (fijado antes de verlo)
- Si todo el intervalo de Δ queda por debajo de 0, el comparador supera a A en este panel.
- Si todo el intervalo queda por encima de 0, A supera al comparador en este panel.
- Si el intervalo incluye 0, la diferencia queda sin resolver, cualquiera que sea el signo de la estimación.
- Son cuatro comparaciones exploratorias y no se corrige por comparaciones múltiples. Ninguna se usa para afirmar equivalencia, superioridad general ni rentabilidad.
- Todos los resultados previstos se publican, sea cual sea su signo, y se escriben en la memoria aunque desfavorezcan a la red con atención.

## 8. Controles
- Alineación por fila de las 200 000 filas de prueba, de las etiquetas y de los días contra el archivo del ensamble de A.
- Escalado igual al de A, S y Sp.
- La prueba no se abre durante el entrenamiento ni para elegir época o modelo.
- Cualquier desviación respecto de este protocolo se anota en el registro de ejecución y se declara en la memoria.
- La grabación en vivo (registrador oficial y su vigilante) no se toca; los entrenamientos usan pocos hilos.

## 9. Archivos
Programa: `C:\tscmp\src\comparadores_prueba.py`. Resultados: `C:\tscmp\out\todos_comparadores\`. La suma de verificación SHA-256 de este protocolo y del programa se calcula antes de entrenar y se guarda junto a ellos.
