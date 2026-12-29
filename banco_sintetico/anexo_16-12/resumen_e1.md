| red | tarea y p | acierto a 4 000 pasos (3 semillas) | recuperan a 4 000 | acierto a 12 500 pasos (3 semillas) | recuperan a 12 500 |
|---|---|---|---:|---|---:|
| lstm | posicional, p = 0.80 | 0.505 / 0.504 / 0.498 | 0 de 3 | 0.496 / 0.496 / 0.502 | 0 de 3 |
| lstm | posicional, p = 0.65 | 0.502 / 0.505 / 0.498 | 0 de 3 | 0.496 / 0.496 / 0.506 | 0 de 3 |
| lstm | lejano, p = 0.80 | 0.502 / 0.502 / 0.500 | 0 de 3 | 0.499 / 0.500 / 0.497 | 0 de 3 |
| lstm | repetitivo, p = 0.80 | 0.500 / 0.506 / 0.551 | 0 de 3 | 0.615 / 0.496 / 0.615 | 0 de 3 |
| lstm | continuo2, p = 0.80 | 0.498 / 0.505 / 0.502 | 0 de 3 | 0.502 / 0.498 / 0.498 | 0 de 3 |
| lstm | mayoria5, p = 0.80 | 0.496 / 0.497 / 0.502 | 0 de 3 | 0.503 / 0.503 / 0.502 | 0 de 3 |
| gru | posicional, p = 0.80 | 0.503 / 0.504 / 0.499 | 0 de 3 | 0.497 / 0.496 / 0.505 | 0 de 3 |
| gru | posicional, p = 0.65 | 0.500 / 0.504 / 0.505 | 0 de 3 | 0.501 / 0.496 / 0.505 | 0 de 3 |
| gru | lejano, p = 0.80 | 0.500 / 0.501 / 0.500 | 0 de 3 | 0.498 / 0.499 / 0.499 | 0 de 3 |
| gru | repetitivo, p = 0.80 | 0.602 / 0.624 / 0.499 | 0 de 3 | 1.000 / 1.000 / 0.498 | 2 de 3 |
| gru | continuo2, p = 0.80 | 0.502 / 0.497 / 0.503 | 0 de 3 | 0.502 / 0.965 / 0.498 | 1 de 3 |
| gru | mayoria5, p = 0.80 | 0.497 / 0.497 / 0.502 | 0 de 3 | 0.667 / 1.000 / 1.000 | 2 de 3 |

Predicción fijada: ninguna celda (LSTM o GRU × 6 condiciones) llega a 3 de 3 a 12 500 pasos. **Veredicto: CONFIRMADA (ninguna celda recurrente alcanzó recuperación en 3 de 3 semillas a 12 500 pasos).**
Celdas con recuperación parcial (1 o 2 de 3) a 12 500 pasos: 3 de 12: gru repetitivo p=0.80 (2 de 3); gru continuo2 p=0.80 (1 de 3); gru mayoria5 p=0.80 (2 de 3)

Control de identidad a 4 000 pasos frente a o2\ (36 corridas): diferencia máxima de acierto = 0.00e+00 (idénticas)
