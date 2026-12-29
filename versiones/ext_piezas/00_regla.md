# RG pieza por pieza (25/12/2026). Regla escrita antes de calcular ninguna cifra

**Pregunta.** Cuánto usa RG cada una de sus piezas. No pregunta si la pieza hace falta: para eso habría que entrenar otra red sin ella.

**Qué se hace.** Se toman las tres RG ya entrenadas con los días hasta el 30/09/2023 (`out/ext_rg_tiempo/c3_RG_s201, s202, s203`). No se entrena nada ni se cambia ningún peso. En cada medida se anula una sola pieza y se vuelve a calcular el AUC.
- **Anular** una señal es cambiarla por su valor medio, calculado con 20 000 ventanas de entrenamiento (semilla 25). Así la pieza sigue en su sitio, pero ya no dice nada de cada ejemplo.
- En la atención, anular es dar el mismo peso a los 32 pasos. Se mide aparte quitar solo la parte que depende del contenido y dejar la que depende de la distancia.
- En el olvido, cada neurona conserva su olvido medio.

**Filas.** 200 000 filas al azar (semilla 25) de los 28 días del 02 al 29/10/2023. Son días ya usados en `ext_rg_tiempo`, `ext_memoria` y `ext_dudas`. No se abren R43, los 58 días de prueba ni los días nuevos.

**Cómo se lee.** Caída media de AUC de las tres redes. «Muy usada», 0,005 o más. «Usada», de 0,001 a 0,005. «Poco usada», de 0,0002 a 0,001. «Casi no se usa», menos de 0,0002. Si las tres redes no caen en el mismo sentido, se dice.

**Límites.** Es dependencia, no ventaja: la red se entrenó contando con la pieza y otra podría suplirla. Las caídas no se suman, porque las piezas se solapan. Es exploratorio, de un solo mes ya usado. No cambia RG, ni sus reglas de enero, ni las hipótesis. Se publican todas las piezas, también las que salgan cerca de cero.

**Comprobaciones.** El cálculo propio sin anular nada tiene que dar las mismas salidas que la red original (error máximo 1e-4 en la puntuación) y el mismo AUC que `pred_c3.npz` en esas filas.
