# ¿Por qué la atención aporta tan poco en RG? RG con y sin memoria (24/12/2026)
Escrito el 24/12/2026 antes de entrenar y antes de conocer el resultado de las 21 redes de `ext_pista`. Pedido por el autor ese día («ejecuta tu mejor recomendación»).

**Qué se sabe al escribir.** En 84 días de 2023, RG supera a RG-S (la misma red sin atención) por solo +0,00059. En el corte c3, el de esta prueba, por +0,00069. RG empata con su control. También se conocen los resultados de la tesis, donde la neurona vuelve a cero cada segundo y la red con atención supera a su base por +0,00624 (otros días).
**Pregunta.** RG llega al pasado por dos caminos, la memoria y la atención. ¿La atención suma poco porque la memoria ya hace ese trabajo, o porque en el pasado hay poco que aprovechar?
**Carácter.** Exploratorio. Un activo, un mes y tres semillas. No cambia título, objetivos, hipótesis ni RG. No toca los 58 días de prueba, la validación ni los datos nuevos. Se publica salga lo que salga.

## Diseño
| | Con atención | Sin atención |
|---|---|---|
| Con memoria | RG, ya entrenada | RG-S, ya entrenada |
| Sin memoria | RG-SM, por entrenar | RG-S-SM, por entrenar |

- **Sin memoria:** el estado de las neuronas de las dos memorias (1 s y 100 ms) vuelve a cero antes de cada paso. No pasa nada de un paso al siguiente: ni potencial, ni espigas, ni conexiones recurrentes. RG-SM solo llega al pasado por la atención. RG-S-SM no llega: ve el segundo actual y el último tramo de 100 ms.
- **Lo demás es igual:** código, entrada, 60 épocas, semillas 201, 202 y 203, y las mismas ventanas por semilla. RG-SM tiene 57 819 parámetros y RG-S-SM 38 945, como las originales. Las conexiones recurrentes están pero no actúan.
- **Un ajuste necesario:** el olvido de todas las neuronas de memoria empieza en la mitad. Con el estado a cero, el olvido solo escala la entrada, y las neuronas lentas casi no dispararían: del 21 % al 1 % en la medida sin etiquetas de `mide_inicio.py`. Con este ajuste disparan casi como en RG (32 % frente a 34 % en la memoria de 1 s). Después se aprende como siempre.
- **Datos:** corte c3 de `ext_rg_tiempo`. Entrenamiento del 16/05 al 30/09/2023 y evaluación del 02 al 29/10/2023, 28 días y todas sus filas elegibles.

## Qué se mide (AUC, media de las tres semillas emparejadas)
- **Atención sin memoria** = RG-SM − RG-S-SM. Es la medida principal.
- **Atención con memoria** = RG − RG-S. Ya conocida.
- **Memoria sin atención** = RG-S − RG-S-SM.
- **Memoria con atención** = RG − RG-SM. Descriptiva.

Intervalos del 95 % con el remuestreo de `ext_rg_tiempo` para c3 (bloques de 2 días, 10 000 réplicas, semilla 20261233, mismos sorteos para todas).

## Veredictos, fijados antes de entrenar
| Veredicto | Condición | Frase permitida |
|---|---|---|
| A. La memoria hace ese trabajo | Atención sin memoria ≥ +0,0020, positiva en las 3 semillas, y mayor que con memoria con el intervalo de esa diferencia sobre cero | «Sin memoria, la atención aporta bastante más. En RG, la memoria ya cubre gran parte de ese trabajo» |
| B. En el pasado hay poco | Atención sin memoria y memoria sin atención < +0,0010, con los dos límites superiores < +0,0020 | «En ese mes, ni la memoria ni la atención sumaron mucho a lo que ya dice el último instante» |
| C. La memoria aprovecha algo que la atención no | Atención sin memoria < +0,0010 y memoria sin atención ≥ +0,0020, con su límite inferior > +0,0010 | «El pasado aporta a través de la memoria. La atención por sí sola no lo aprovechó» |
| Sin conclusión | Todo lo demás | «La prueba no permite decidir» |

+0,0020 es unas tres veces lo que aporta la atención con memoria en ese mes. El veredicto C es desfavorable para la atención y se publica igual.

**Lo que ningún veredicto permite decir:** que la atención supere al control de RG, que la explicación valga para otros meses o activos, o que en Bitcoin no exista información lejana. En A, se podrá decir que el empate con el control es compatible con esta explicación, no que quede demostrada: el control no se entrena sin memoria.

## Reglas
Un solo intento y una sola evaluación, con las 6 redes completas. No se mira ninguna métrica de evaluación antes. Si una red falla, se repite con la misma semilla y se anota. No se cambian redes, umbrales ni frases después.
