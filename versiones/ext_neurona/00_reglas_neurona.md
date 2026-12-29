# ¿Importa que la neurona sea TS-LIF? (25/12/2026)
Escrito el 25/12/2026 antes de entrenar. Pedido por el autor ese día («exprime todo mi procesador para ejecutar estos runs mas importantes»), después de que se le propusieran estas 6 redes.

**Qué se sabe al escribir.** En octubre de 2023, RG obtuvo 0,89424 y RG-S, su versión sin atención, 0,89356: la atención suma +0,00069. En las RG ya entrenadas, anular lo que se lee del soma baja el AUC en 0,01940 y anular lo de la dendrita, en 0,00998 (`ext_piezas`). Eso dice que la red usa los dos compartimentos, no que los necesite. Nunca se entrenó RG con neuronas LIF simples, y la tesis lo reconoce (v7, páginas 71 y 74).
**Preguntas.** (a) ¿RG rinde más con neuronas TS-LIF que con LIF simples? (b) ¿La atención ayuda más con unas que con otras?
**Carácter.** Exploratorio. Un activo, un mes ya usado y tres semillas. No cambia título, objetivos, hipótesis ni RG. No toca los 58 días de prueba, la validación ni los datos nuevos. Se publica salga lo que salga.

## Redes nuevas (semillas 201, 202 y 203)
| Red | Qué es | Parámetros |
|---|---|---|
| RG-LIF | RG con neuronas LIF en las dos memorias | 57 819 |
| RG-S-LIF | RG-S, la base sin atención, con neuronas LIF en las dos memorias | 38 945 |

- **LIF simple:** queda un solo compartimento, la dendrita, con su olvido variable y sus conexiones recurrentes. El soma no influye en nada. Donde la red leía el soma, lee otra vez la dendrita, para no cambiar el tamaño de las capas. Los 80 parámetros del umbral del soma quedan sin uso, y también las conexiones que salían de él.
- Las dos capas del presente y el código de entrada siguen siendo TS-LIF en las cuatro redes.
- **Lo demás es igual que en `ext_memoria` y `ext_dudas`:** entrada, 60 épocas, tasa, ventanas por semilla y corte c3. Se entrena del 16/05 al 30/09/2023 y se mide del 02 al 29/10/2023, 28 días y todas sus filas elegibles. RG y RG-S ya están entrenadas y no se repiten.

## Comparaciones que deciden (AUC, media de las tres semillas emparejadas, intervalo del 97,5 % porque son dos)
**(a) Neurona:** RG − RG-LIF.

| Veredicto | Condición | Frase permitida |
|---|---|---|
| TS-LIF RINDE MÁS | Media de +0,0005 o más, 3 semillas positivas e intervalo sobre cero | «En ese mes, RG rindió más con neuronas TS-LIF que con LIF simples» |
| LIF RINDE MÁS | Lo mismo, con signo contrario | «En ese mes, RG rindió más con neuronas LIF simples» |
| PRÁCTICAMENTE IGUAL | Intervalo entero dentro de ±0,0005 | «En ese mes, RG rindió prácticamente igual con las dos neuronas» |
| SIN CONCLUSIÓN | Cualquier otro caso | «La prueba no permite decidir» |

**(b) Atención según la neurona:** (RG − RG-S) − (RG-LIF − RG-S-LIF).

| Veredicto | Condición | Frase permitida |
|---|---|---|
| AYUDA MÁS CON TS-LIF | 3 semillas positivas e intervalo sobre cero | «La atención ayudó más con TS-LIF». Si la media no llega a +0,0005 se añade «por una diferencia muy pequeña» |
| AYUDA MÁS CON LIF | Lo mismo, con signo contrario | «La atención ayudó más con LIF», con el mismo añadido |
| PRÁCTICAMENTE IGUAL | Ninguna de las anteriores e intervalo dentro de ±0,0005 | «La atención ayudó prácticamente lo mismo con las dos neuronas» |
| SIN CONCLUSIÓN | Cualquier otro caso | «La prueba no permite decidir» |

## Medidas que solo describen (intervalo del 95 %)
RG-S − RG-S-LIF (neurona sin atención), RG − RG-S (atención con TS-LIF) y RG-LIF − RG-S-LIF (atención con LIF).

## Límites que se declaran siempre
- Con el mismo número de neuronas, una TS-LIF guarda dos valores y una LIF, uno. Si gana la TS-LIF, no se separa la neurona de esa memoria mayor. Haría falta otra red, con dos LIF sin conexión entre sí.
- Solo cambian las neuronas de las memorias, no las del presente.
- Es RG, no la red de las hipótesis. No vale para otros meses ni activos.

## Reglas
Un solo intento y una sola evaluación, con las 6 redes completas. No se mira ninguna métrica de evaluación antes. Si una red falla, se repite con la misma semilla y se anota. No se cambian redes, umbrales ni frases después. Las redes pueden entrenarse a la vez que R64: comparten procesador, no datos de evaluación.
