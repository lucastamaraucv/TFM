# Aclaración a las cuatro pruebas con datos nuevos (04/12, A1, TS-LIF-CTX y TS-LIF-CTX-S)

Autorizada por el autor el 23/12/2026 a las 22:59 de Perú (24/12/2026, 03:59 UTC): `DECISION_AUTOR_23-12.md`. Acompaña a los protocolos originales, que se conservan íntegros. No cambia redes, semillas, umbrales, número de días ni fechas límite. Para escribirla no se ha mirado ningún precio, rasgo, clase ni AUC de esas pruebas.

## 0. En qué momento se escribe
| Prueba | Primer día UTC | Estado al autorizar |
|---|---|---|
| 04/12 | 05/12/2026 | Días ya grabados, sin abrir |
| A1 | 21/12/2026 | Días ya grabados, sin abrir |
| TS-LIF-CTX | 23/12/2026 | Primer día terminado, sin abrir |
| TS-LIF-CTX-S | 24/12/2026 | Primer día en curso desde hacía cuatro horas, sin abrir |
| RG | 25/12/2026 | Todavía sin datos |

Por lo tanto, para las cuatro primeras es una modificación posterior al inicio de la grabación y anterior a la apertura. Así se declarará en la memoria.

## 1. `pe60` (las cuatro pruebas)
**Hecho.** Las redes se entrenaron con `pe60 = caos_vivo.pe_rapida(mid)`. Los grabadores guardan `pe60` calculado sobre `r1`. Con el 24/11/2023, día de desarrollo, rehacerlo desde `mid` dio valores idénticos a los del entrenamiento. La columna grabada no coincide.
**Regla.** Antes de puntuar se rehace desde `mid`, por día UTC completo y con vacío donde falte el segundo, en la laptop y con el entorno `tialifms`: `mid` en float64, d = 4, w = 60, mínimo 48 patrones válidos y conversión final a float32. La columna grabada no se usa. «Diez rasgos finitos» se aplica al valor rehecho, antes de escalar. Es más estricto que el entrenamiento, que admitía vacíos y los convertía en cero.
**Por qué.** Si se usara la columna grabada, todas las redes recibirían una entrada distinta de la que aprendieron.

## 2. Días perdidos de la laptop (solo TS-LIF-CTX y TS-LIF-CTX-S)
**Problema.** La laptop puede suspenderse. Los dos protocolos nombran como única fuente su grabador y necesitan 40 días válidos antes del 05/02/2027.
**Regla.** Cada día UTC procede de una sola fuente, completo. Nunca se mezclan fuentes dentro de un día ni se rellena un segundo suelto.
1. PostgreSQL de la laptop, si el día es válido según el protocolo.
2. Si no lo es, el respaldo SQLite de la otra PC (`vivo_respaldo.sqlite`), si ese día es válido con el mismo criterio.
3. Si tampoco, la tabla `vivo_fut_rasgos_1s` del grabador de 100 ms, con el mismo criterio.
4. Si ninguna lo cumple, el día se salta, como en el protocolo.

La elección usa solo marcas de tiempo, validez y conteos.
**Condición previa.** Al abrir, y antes de calcular ningún AUC, cada respaldo se compara con PostgreSQL en todos los días válidos comunes. El porcentaje se calcula una sola vez, con todos los segundos comparables juntos y antes de elegir los 40 días. Se admite si al menos el 99,9 % de los segundos con etiqueta válida en ambos coincide en `mid`, en los nueve rasgos (diferencia absoluta de 1e-6 como máximo) y en `d1`. Dos valores ausentes a la vez cuentan como coincidencia. Sin segundos comparables, o si falla la comprobación, ese respaldo queda excluido. Si quedan menos de 40 días, no hay decisión.
**Decisión.** Si PostgreSQL completa 40 días válidos antes del límite, decide solo el protocolo original, aunque después fallen los filtros de filas. En caso contrario, al alcanzar el límite se toman los primeros 40 días válidos con la prioridad indicada, sin sustituciones posteriores. Se publica de qué fuente viene cada día.

## 3. Orden de apertura si A1 sigue sin resolverse (solo TS-LIF-CTX y TS-LIF-CTX-S)
**Problema.** Los protocolos piden abrir en el orden A1, TS-LIF-CTX y TS-LIF-CTX-S. El límite de A1 es el 20/02/2027 y el de las otras dos, el 05/02/2027. Si A1 no ha reunido sus días el 05/02, el orden y los límites no se pueden cumplir a la vez.
**Regla.** Si el 05/02/2027 A1 no se ha abierto, TS-LIF-CTX y TS-LIF-CTX-S pueden abrirse en ese orden. Esta excepción autoriza expresamente calcular las predicciones y los AUC de A1 y A0 que exigen esos dos protocolos, aunque A1 siga pendiente. No autoriza calcular antes de tiempo el contraste propio de A1. La dependencia que resulta se declara. A1 se abre después según su propio protocolo. Su resultado no cambia nada de las otras dos, y ninguna decisión sobre A1 usa lo visto en ellas. Es un cambio de orden, no de contenido.

## 4. RG comparte días con las cuatro pruebas
**Hecho.** La prueba de RG (`PROTOCOLO_COHORTE_RG_23-12.md`) usa los primeros 20 días válidos desde el 25/12/2026. Esos días también pertenecen a las pruebas del 04/12 (hasta su límite), A1, TS-LIF-CTX y TS-LIF-CTX-S. RG se abre el 16/01/2027, antes que A1, TS-LIF-CTX y TS-LIF-CTX-S. Los protocolos originales no lo preveían.
**Condiciones.**
- Durante la apertura de RG no se puntúa ninguna red congelada de las otras cuatro pruebas, ni CS10. Las demás aperturas conservan sus propias obligaciones.
- La apertura de RG es automática y muestra solo resultados agregados. No se consultan predicciones ni resultados por día hasta resolver TS-LIF-CTX y TS-LIF-CTX-S.
- Ninguna regla, red, fila, fecha ni decisión de las otras pruebas puede cambiar después de abrir RG. Sus programas quedan fijados antes del 25/12/2026 00:00 UTC.
- El resultado del 04/12, que se resuelve antes, tampoco puede cambiar la prueba de RG.
- En la memoria se declaran el solapamiento, la dependencia estadística y que esta excepción se añadió después de escribir los protocolos.

**Lo que no se puede evitar.** El AUC de RG en esos días dará una idea general de lo fáciles o difíciles que son. No dice nada de las diferencias que miden las otras pruebas, y sus reglas ya no se pueden tocar.
