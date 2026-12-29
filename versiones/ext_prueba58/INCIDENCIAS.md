# Incidencias de la medición en los 58 días (28/12/2026)
- 11:42. El programa se detuvo al preparar los datos, antes de cargar ninguna red y de calcular ninguna puntuación. Las 200 000 filas, etiquetas y días ya habían coincidido con los guardados. Falló una comprobación añadida que comparaba las últimas 1 000 filas del panel corto (hasta el 13/01/2024) con el completo. La última fila del corto es la medianoche del 14/01, que trae el archivo del 13/01. En el panel completo esa medianoche sale del archivo del 14/01. El 14/01 no es día de entrenamiento, validación ni prueba.
- Corrección: la comprobación compara ahora todas las filas del panel corto menos esa. No cambia ningún dato, red, fila ni cuenta. El sello anterior se conserva como `SELLO_1.json` y se fija otro antes de seguir.

## Después del resultado (28/12/2026)
- La evaluación terminó a las 12:36 sin fallos. `verifica_aparte.py` rehízo los AUC con sklearn (diferencia máxima 2e-9) y varios intervalos con otros sorteos.
- `extra_descriptivo.py` compara la red con atención, el control y la base con datos de 100 ms entre sí, con las predicciones ya guardadas. Esa cuenta no estaba en las reglas y se hizo después de ver el resultado. Solo es descriptiva.
