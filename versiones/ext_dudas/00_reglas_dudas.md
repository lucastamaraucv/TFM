# ¿De quién es la mejora de la atención sin memoria? (24/12/2026)
Escrito el 24/12/2026 antes de entrenar. Pedido por el autor ese día («ejecuta el plan, trabaja de forma autónoma hasta que no quede dudas»).

**Qué se sabe al escribir.** En octubre de 2023, sin memoria, RG con atención (RG-SM) supera a RG sin atención ni memoria (RG-S-SM) por +0,00305. Con memoria, la atención suma +0,00069 y RG empata con su control (RG 0,89424, RG-Sp 0,89426). En la validación, una copia de RG con pesos fijos quedó 0,00009 por encima de RG.
**Pregunta.** Esos +0,00305, ¿vienen del tamaño (57 819 parámetros frente a 38 945), de poder ver el pasado o de elegir a dónde mirar?
**Carácter.** Exploratorio. Un activo, un mes ya usado y tres semillas. No cambia título, objetivos, hipótesis ni RG. No toca los 58 días de prueba, la validación ni los datos nuevos. Se publica salga lo que salga.

## Redes nuevas (semillas 201, 202 y 203)
| Red | Qué es | Parámetros | Ve el pasado | Elige a dónde mirar |
|---|---|---|---|---|
| RG-Sp-SM | Control de RG, sin memoria | 57 803 | No | No |
| RG-R-SM | RG con pesos fijos, sin memoria | 54 531 | Sí | No. Aprende un peso por retardo y neurona, igual para todos los ejemplos |
| RG-R | RG con pesos fijos y con memoria. Complemento descriptivo, no decide | 54 531 | Sí | No |

- **Sin memoria** significa lo mismo que en `ext_memoria`: el estado de las neuronas vuelve a cero antes de cada paso y el olvido inicial se pone en la mitad. Se usa el mismo código.
- **Lo demás es igual:** entrada, 60 épocas, tasa, ventanas por semilla y corte c3. Se entrena del 16/05 al 30/09/2023 y se mide del 02 al 29/10/2023, 28 días y todas sus filas elegibles.

## Comparaciones que deciden (AUC, media de las tres semillas emparejadas)
1. RG-SM − RG-Sp-SM: frente a una red del mismo tamaño.
2. RG-SM − RG-R-SM: frente a ver el pasado sin elegir.

**RG gana una comparación** si la media es de +0,0005 o más, las 3 semillas son positivas y el intervalo del 97,5 % queda sobre cero. El +0,0005 es el margen que ya se pidió a RG frente a su control en los 84 días. Se usa el 97,5 % porque son dos comparaciones.

| Veredicto | Condición | Frase permitida |
|---|---|---|
| GANA A LAS DOS | Gana 1 y 2 | «Sin memoria, la atención aporta algo propio en ese mes. No lo explican el tamaño ni ver el pasado con pesos fijos» |
| GANA SOLO AL CONTROL | Gana 1, no 2 | «Lo útil es ver el pasado. Elegir a dónde mirar no mostró la ventaja pedida» |
| NO GANA A NINGUNA | No gana 1 ni 2 | «La mejora de la atención sin memoria no se le puede atribuir a ella» |
| SIN CONCLUSIÓN | Gana 2, no 1 | «La prueba no permite decidir» |

## Medidas que solo describen (intervalo del 95 %)
- **Reparto de los +0,00305:** tamaño (RG-Sp-SM − RG-S-SM), ver el pasado sin elegir (RG-R-SM − RG-Sp-SM) y elegir (RG-SM − RG-R-SM).
- **Efecto de la memoria en el empate:** (RG-SM − RG-Sp-SM) − (RG − RG-Sp). Si el intervalo queda sobre cero, se puede decir: «al quitar la memoria, RG se separa de su control».
- **Elegir con memoria:** RG − RG-R, y la diferencia con elegir sin memoria.

## Comprobación sin entrenar, con las 5 RG de la señal escondida
La atención de la memoria de 1 s se cambia, después de entrenar, de dos formas: por su perfil medio (el peso medio de cada retardo y cabeza en 20 000 filas de entrenamiento, así que ya no elige) y por pesos iguales. Se mide qué parte del premio conserva RG en cada una de las cuatro monedas.
- **Regla:** «RG usa su atención en esa moneda» si con el perfil medio pierde al menos la mitad de lo que recuperaba, en 4 o más de las 5 semillas. Si no, «no se ve un uso claro».
- Muestra de qué depende una red ya entrenada. No prueba que la atención sea necesaria ni que dé ventaja.

## Límites que se declaran siempre
- El control sin memoria no puede ver el pasado. Ganarle es lo esperable y solo descarta el tamaño.
- Ningún veredicto permite decir que RG supere a su control con memoria, ni que la explicación valga para otros meses o activos.

## Reglas
Un solo intento y una sola evaluación, con las 9 redes completas. No se mira ninguna métrica de evaluación antes. Si una red falla, se repite con la misma semilla y se anota. No se cambian redes, umbrales ni frases después.
