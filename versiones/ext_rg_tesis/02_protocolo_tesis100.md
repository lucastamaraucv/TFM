# Las tres redes de la tesis con los datos de RG (23/12/2026, 13:40, fijado antes de entrenar)
**Por qué.** El autor pidió comparar RG con la base TS-LIF de la tesis. En las 200 000 filas de R43, RG saca 0,86424 y la base S 0,84361 (+0,02063), pero RG recibe más datos. Falta la comparación con los mismos datos.
**Qué se entrena.** A (A0, con atención), S (base) y Sp (control), semillas 20261022 a 20265022. `tesis100.py` ejecuta el entrenador original de la tesis con su receta. Solo cambia la entrada: cada segundo lleva 161 canales (los 21 de RG y los diez tramos de 100 ms de ese segundo). Contiene todo lo que ve RG y algo más, así que la entrada no favorece a RG. Parámetros: S 16 525, A 21 197.
**Diferencia que queda.** La receta: las redes de la tesis conservan la suya (parada por paciencia, tasa 0,001); RG usa la de la campaña de 100 ms. La diferencia RG − S mide arquitectura y receta juntas, no solo la atención.
**Evaluación.** Una vez, en las 200 000 filas de R43, con las predicciones de RG ya guardadas (3 semillas) y las 5 semillas de cada red. R43 ya se ha usado muchas veces: es exploratorio y no elige nada.

| Contraste | Exigencia |
|---|---|
| RG − S con los mismos datos | media ≥ +0,001 y límite inferior del IC 98,33 % > 0 |
| A − S con los datos nuevos | media ≥ +0,001, al menos 4 de 5 semillas y límite inferior del IC 98,33 % > 0 |
| A − Sp con los datos nuevos | media ≥ +0,0005, al menos 4 de 5 semillas y límite inferior del IC 98,33 % > 0 |

RG − A y RG − Sp con los mismos datos se publican como descriptivos. Bootstrap circular pareado, bloques de 2 días, 14 por réplica, 10 000 réplicas, semilla 20270302.
**Qué no permite decir.** Que RG gane a S no prueba que su atención sea la causa: eso lo miden RG − RG-S y RG − RG-Sp, y no llegaron al margen. No se abre la prueba congelada ni ninguna cohorte.
**Orden.** S primero, y su contraste con RG se puede leer antes que los de A y Sp.
