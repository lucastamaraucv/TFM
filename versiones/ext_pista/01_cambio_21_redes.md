# Cambio del 24/12/2026: de 85 redes a 21
**Cuándo.** Escrito el 24/12/2026 antes de las 16:00. En ese momento había una sola red terminada (N3q20, RG-S, semilla 301) y no se había calculado ningún resultado de evaluación.
**Por qué.** El autor pidió concentrar el cómputo en las redes que deciden, protegen y explican el veredicto.

| Condición | Redes | Semillas | Para qué |
|---|---|---|---|
| N3q20 | RG y RG-Sp | 301 a 305 | El veredicto |
| N3q20 | RG-R | 301 a 305 | Si hace falta elegir a dónde mirar |
| TRq20 | RG y RG-Sp | 301 a 303 | Si una ventaja sería un error de la prueba |

**Qué no cambia.** El contraste único RG − RG-Sp en N3q20, el margen 0,0044, los cuatro veredictos y sus frases, los datos, las monedas, las épocas, las semillas y la regla de evaluar una sola vez.
**Qué se retira.** Las otras 64 redes: base y GRU en N3q20 y TRq20, RG-R en TRq20, y todo N2q20, N1q20 y N3q10. La red RG-S 301 ya terminada no se evalúa. Si más adelante se entrenan, serán descriptivas, se dirá que llegaron después y no tocarán el veredicto.
**Qué se pierde.** No se sabrá si el GRU o la base también encuentran las monedas, ni qué pasa con una sola moneda. Se declara.
**Cómo.** `lanzar_21.py` y `evaluar_21.py`. El segundo usa el código fijado de `evaluar_pista.py` y solo cambia la lista de redes y el nombre de la salida.
