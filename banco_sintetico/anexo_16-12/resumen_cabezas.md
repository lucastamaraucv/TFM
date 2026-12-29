
### posicional p=0.60, N=128 000 (paso 4000): acierto de la regla por semilla

| configuración | parámetros | semilla 1 | semilla 2 | semilla 3 | recuperan (≥0,90) | N* por semilla |
|---|---:|---:|---:|---:|---:|---|
| d32h4 (tesis, referencia) | 11382 | 0.501 | 1.000 | 1.000 | 2/3 | 300000, 100000, 100000 |
| d40h4 | 15550 | 1.000 | 1.000 | 1.000 | 3/3 | 100000, 128000, 100000 |
| d40h10 | 16210 | 1.000 | 0.505 | 1.000 | 2/3 | 100000, 400000, 100000 |

### mayoria5 p=0.80, N=128 000 (paso 4000): acierto de la regla por semilla

| configuración | parámetros | semilla 1 | semilla 2 | semilla 3 | recuperan (≥0,90) | N* por semilla |
|---|---:|---:|---:|---:|---:|---|
| d32h4 (tesis, referencia) | 11382 | 1.000 | 1.000 | 1.000 | 3/3 | —, —, — |
| d40h4 | 15550 | 1.000 | 1.000 | 1.000 | 3/3 | —, —, — |
| d40h10 | 16210 | 1.000 | 0.998 | 1.000 | 3/3 | —, —, — |

### tramo11 p=0.80, N=128 000 (paso 4000): acierto de la regla por semilla

| configuración | parámetros | semilla 1 | semilla 2 | semilla 3 | recuperan (≥0,90) | N* por semilla |
|---|---:|---:|---:|---:|---:|---|
| d32h4 (tesis, referencia) | 11382 | 0.934 | 0.996 | 0.986 | 3/3 | —, —, — |
| d40h4 | 15550 | 0.998 | 0.986 | 0.994 | 3/3 | —, —, — |
| d40h10 | 16210 | 0.963 | 0.976 | 0.960 | 3/3 | —, —, — |

Diferencias de semillas que recuperan (10 cabezas − 4 cabezas, DM 40): posicional 0,60 = -1; mayoria5 = +0; tramo11 = +0.
**Veredicto fijado de antemano: 10 cabezas frente a 4 cabezas (mismo DM 40): INFERIOR.** Predicción fijada: EQUIVALENTE (acertada solo si el veredicto es EQUIVALENTE; MIXTO no la confirma).

Intervención de pesos (acierto de la regla, normal / uniforme / permutada) por corrida:
- d40h4 posicional s1: 1.000 / 0.503 / 0.520
- d40h4 posicional s2: 1.000 / 0.513 / 0.520
- d40h4 posicional s3: 1.000 / 0.508 / 0.516
- d40h4 mayoria5 s1: 1.000 / 0.637 / 0.558
- d40h4 mayoria5 s2: 1.000 / 0.638 / 0.556
- d40h4 mayoria5 s3: 1.000 / 0.588 / 0.568
- d40h4 tramo11 s1: 0.998 / 0.742 / 0.626
- d40h4 tramo11 s2: 0.986 / 0.957 / 0.960
- d40h4 tramo11 s3: 0.994 / 0.987 / 0.984
- d40h10 posicional s1: 1.000 / 0.504 / 0.516
- d40h10 posicional s2: 1.000 / 0.527 / 0.520
- d40h10 posicional s3: 1.000 / 0.507 / 0.516
- d40h10 mayoria5 s1: 1.000 / 0.636 / 0.558
- d40h10 mayoria5 s2: 0.998 / 0.638 / 0.556
- d40h10 mayoria5 s3: 1.000 / 0.637 / 0.568
- d40h10 tramo11 s1: 0.963 / 0.960 / 0.953
- d40h10 tramo11 s2: 0.976 / 0.953 / 0.947
- d40h10 tramo11 s3: 0.960 / 0.949 / 0.951
