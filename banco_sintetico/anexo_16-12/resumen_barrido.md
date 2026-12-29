### Métrica primaria: acierto de la regla promedio (cinco puntos de control, tres tareas), por semilla

| configuración | parámetros | semilla 1 | semilla 2 | semilla 3 | semilla 4 | semilla 5 | promedio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 cabeza | 11052 | 0.8438 | 0.8759 | 0.9038 | 0.8034 | 0.8491 | **0.8552** |
| 2 cabezas | 11162 | 0.8676 | 0.9000 | 0.8994 | 0.8705 | 0.8221 | **0.8719** |
| 4 cabezas (tesis) | 11382 | 0.8580 | 0.8337 | 0.8092 | 0.8797 | 0.8957 | **0.8553** |
| 8 cabezas | 11822 | 0.9090 | 0.8709 | 0.7938 | 0.8456 | 0.8184 | **0.8475** |
| 16 cabezas | 12702 | 0.9345 | 0.9097 | 0.9039 | 0.8923 | 0.8928 | **0.9066** |

### Contrastes pareados por semilla (A − B; IC del 95 % con t de Student, solo como referencia frágil con 5 semillas)

| A | B | diferencia media | semillas con A > B | IC 95 % |
|---|---|---:|---:|---|
| 1 cabeza | 2 cabezas | -0.0167 | 2 de 5 | [-0.0606; +0.0272] |
| 1 cabeza | 4 cabezas (tesis) | -0.0001 | 2 de 5 | [-0.0854; +0.0853] |
| 1 cabeza | 8 cabezas | +0.0077 | 3 de 5 | [-0.0774; +0.0928] |
| 1 cabeza | 16 cabezas | -0.0514 | 0 de 5 | [-0.0992; -0.0036] |
| 2 cabezas | 4 cabezas (tesis) | +0.0167 | 3 de 5 | [-0.0637; +0.0970] |
| 2 cabezas | 8 cabezas | +0.0244 | 4 de 5 | [-0.0418; +0.0906] |
| 2 cabezas | 16 cabezas | -0.0347 | 0 de 5 | [-0.0741; +0.0047] |
| 4 cabezas (tesis) | 8 cabezas | +0.0077 | 3 de 5 | [-0.0576; +0.0730] |
| 4 cabezas (tesis) | 16 cabezas | -0.0514 | 1 de 5 | [-0.1054; +0.0026] |
| 8 cabezas | 16 cabezas | -0.0591 | 0 de 5 | [-0.1009; -0.0173] |

### Resultados secundarios por configuración y tarea

| configuración | tarea y p | semillas que recuperan a 128 000 ejemplos | semillas que recuperan a 400 000 ejemplos | acierto medio a 400 000 | N* por semilla | pared media (min) |
|---|---|---:|---:|---:|---|---:|
| 1 cabeza | posicional, p = 0.60 | 4 de 5 | 5 de 5 | 1.000 | 100000, 128000, 100000, 400000, 128000 | 114 |
| 1 cabeza | continuo2, p = 0.80 | 4 de 5 | 5 de 5 | 0.959 | 400000, 100000, 100000, 100000, 100000 | 116 |
| 1 cabeza | tramo11, p = 0.80 | 3 de 5 | 5 de 5 | 0.992 | 300000, 100000, 300000, 100000, 100000 | 288 |
| 2 cabezas | posicional, p = 0.60 | 4 de 5 | 5 de 5 | 1.000 | 100000, 100000, 100000, 128000, 300000 | 123 |
| 2 cabezas | continuo2, p = 0.80 | 4 de 5 | 5 de 5 | 0.965 | 300000, 100000, 128000, 100000, 100000 | 124 |
| 2 cabezas | tramo11, p = 0.80 | 3 de 5 | 5 de 5 | 0.987 | 400000, 100000, 100000, 300000, 100000 | 296 |
| 4 cabezas (tesis) | posicional, p = 0.60 | 3 de 5 | 5 de 5 | 1.000 | 100000, 300000, 300000, 100000, 100000 | 135 |
| 4 cabezas (tesis) | continuo2, p = 0.80 | 4 de 5 | 5 de 5 | 0.959 | 300000, 100000, 100000, 100000, 100000 | 286 |
| 4 cabezas (tesis) | tramo11, p = 0.80 | 4 de 5 | 3 de 5 | 0.791 | >400000, 100000, >400000, 300000, 100000 | 304 |
| 8 cabezas | posicional, p = 0.60 | 2 de 5 | 5 de 5 | 1.000 | 100000, 100000, 300000, 300000, 300000 | 155 |
| 8 cabezas | continuo2, p = 0.80 | 4 de 5 | 5 de 5 | 0.956 | 300000, 100000, 128000, 100000, 100000 | 326 |
| 8 cabezas | tramo11, p = 0.80 | 4 de 5 | 5 de 5 | 0.985 | 400000, 400000, 300000, 100000, 100000 | 141 |
| 16 cabezas | posicional, p = 0.60 | 5 de 5 | 5 de 5 | 1.000 | 100000, 100000, 100000, 100000, 100000 | 395 |
| 16 cabezas | continuo2, p = 0.80 | 5 de 5 | 5 de 5 | 0.963 | 100000, 100000, 100000, 100000, 100000 | 360 |
| 16 cabezas | tramo11, p = 0.80 | 5 de 5 | 5 de 5 | 0.999 | 20000, 100000, 128000, 100000, 100000 | 154 |

Mejor(es) promedio(s) observado(s): **16 cabezas** (0.9066); 4 cabezas: 0.8553 (diferencia con el mejor: 0.0514).
Superioridad descriptiva consistente del mejor (ventaja ≥ 0,01 frente a cada otra y en al menos 4 de 5 semillas): SÍ.
Pares con empate práctico (|diferencia| < 0,01): 1 cabeza y 4 cabezas (tesis); 1 cabeza y 8 cabezas; 4 cabezas (tesis) y 8 cabezas.
**Veredicto fijado de antemano sobre la predicción (4 cabezas queda a menos de 0,01 del mejor promedio; se evalúa independientemente de la superioridad consistente): REFUTADA.**
