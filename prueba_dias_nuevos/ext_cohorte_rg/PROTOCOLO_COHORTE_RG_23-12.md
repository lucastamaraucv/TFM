# Prueba de RG con datos nuevos: 20 días desde el 25/12/2026

Autorizada por el autor el 23/12/2026 a las 22:59 de Perú (24/12/2026, 03:59 UTC): `DECISION_AUTOR_23-12.md`. Sustituye al borrador de 40 días (`C:\tscmp\borradores_23-12\BORRADOR_PROTOCOLO_RG.md`), que nunca se fijó. Es independiente de los protocolos del 04/12 (A0 − Sp), 20/12 (A1 − A0), 22/12 (TS-LIF-CTX) y 22/12 (TS-LIF-CTX-S). No los modifica.

## 1. Pregunta y origen
¿RG supera a la red base y a la red de control de la tesis cuando las tres disponen de la misma información de mercado y se miden en días que ninguna ha visto? S y Sp reciben además una historia más larga a 100 ms: 320 tramos, frente a los 32 de RG.

RG salió de 19 variantes comparadas en días de desarrollo y se midió una vez en validación (R43), donde obtuvo 0,86424. En esas filas la base de la tesis con los datos de RG obtuvo 0,85142 (+0,01282 a favor de RG). La regla escrita en `C:\tscmp\ext_rg_tesis\00_pregunta_rg.md` descartaba a RG como prueba de la atención, porque no superó a sus propias versiones sin atención por el margen fijado. Por eso aquí la pregunta principal es otra: el rendimiento de la red completa.

**Qué se sabe al escribir esto.** No se conoce el resultado del control Sp con los datos de RG: aún no se ha entrenado. Tampoco el de la prueba de RG en 84 días de 2023 (`C:\tscmp\ext_rg_tiempo`), que sigue en marcha. Ninguno de los dos podrá cambiar estas reglas.

## 2. Datos
- **Fuente única:** archivos `btc_100ms_AAAA-MM-DD.sqlite` del programa `grabador_100ms.exe` (SHA-256 f29a03437cb439dc05af098b145e25b51247cbb25a44d1d0784baf8a409ec8cb), que corre en otra PC. No hay respaldo de otra fuente, porque ninguna otra guarda el detalle de 100 ms.
- **Días:** los primeros 20 días UTC válidos desde el 25/12/2026 00:00 UTC. El último posible es el 15/01/2027. Son 22 días posibles.
- **Día válido:** al menos 77 760 segundos distintos con `ok = 1` (el 90 % del día), contados en `tramos_100ms`, y al menos una fila elegible. El archivo debe estar cerrado y con su huella anotada. Un archivo ausente se declara perdido. Un archivo con huella distinta solo se acepta si se recupera la copia idéntica. Un día no válido se salta y se informa.
- **Selección:** la elegibilidad completa se comprueba solo durante la apertura, recorriendo los días en orden y antes de calcular predicciones. Se toman los primeros 20 que cumplan las dos condiciones. Después no se sustituye ninguno.
- **Si no hay 20 días válidos,** se informa la cobertura y la prueba queda sin decisión. No se amplía el plazo ni se baja el número.
- **Antes de abrir** solo se consultan marcas de tiempo, `ok`, validez de la etiqueta y conteos. Ni precios, ni rasgos, ni clases, ni AUC.

**Por qué 20 días.** Es el menor número que se consideró defendible antes de grabar el primero: diez bloques de dos días. Con la variación entre días vista en validación, el intervalo tendría una semianchura cercana a 0,003, suficiente para una ventaja como la observada frente a la base (+0,0128). Puede no bastar para el control, y se declara.

## 3. Filas
Las mismas para todas las redes. Una fila entra si cumple todo esto:
- sus 32 segundos son únicos, consecutivos, del mismo día UTC y con `ok = 1`;
- los 21 datos por segundo y los 320 tramos de 100 ms de 14 canales son finitos antes de escalar, sin rellenar ninguno (RG solo usa los últimos 32 tramos, pero el filtro es igual para todas);
- el segundo siguiente existe, es único, consecutivo y del mismo día;
- `valido1 = 1` y `d1` es finito y distinto de cero. Subida es 1 y bajada es 0.

`pe60` se rehace desde el precio medio con la regla del apartado 1 de `ACLARACION_23-12.md` (`caos_vivo.pe_rapida`, por día UTC completo, en la laptop y con el entorno `tialifms`). La columna grabada no se usa. Los escalados son los guardados en el entrenamiento, sin reajustar.

## 4. Redes
Cinco semillas de cada una. No se sustituye ninguna corrida por su rendimiento.

| Papel | Red | Semillas | Carpeta |
|---|---|---|---|
| Evaluada | RG | 101 a 105 | `C:\tscmp\out\ext_rg_tesis` y `C:\tscmp\out\ext_micro` |
| Base de la tesis, con los datos de RG | S | 20261022 a 20265022 | `C:\tscmp\out\ext_tesis100` |
| Control de la tesis, con los datos de RG | Sp | 20261022 a 20265022 | `C:\tscmp\out\ext_tesis100` |
| Versiones propias de RG | RG-S (sin atención) y RG-Sp (control) | 101 a 105 | `C:\tscmp\out\ext_rg_tesis` |
| Descriptivas | RG-R, RG-B, GRU2eg, LSTM2eg y A con los datos de RG | cinco de cada una | las mismas carpetas |
| Descriptivas sin red | GBM4, GBM6, ExtraTrees, logística y la regla del desequilibrio | — | `C:\tscmp\out\ext_rg_tesis` |

Las huellas de pesos, código y escalados van en `HUELLAS_RG.txt`. S, Sp y A se entrenan con `C:\tscmp\ext_rg_tesis\02_protocolo_tesis100.md`, escrito antes. Sp y A terminan el 24/12, y sus huellas se añaden antes del 25/12/2026 00:00 UTC. Si alguna de las diez no estuviera lista a esa hora, el contraste que la necesita queda sin decisión.

**Fallos.** Las huellas y la carga estricta se verifican antes de consultar los datos. Si una semilla que decide resulta irrecuperable, todo contraste que la necesite queda sin decisión. No se excluye, no se sustituye y no se reentrena.

**Durante esta apertura no se puntúa ninguna red congelada de las otras cuatro pruebas** (A0, S, Sp, A1, CTX, CTX-R, CS, CS-R, CS-B, ni los comparadores con diez rasgos). Tampoco CS10, que es TS-LIF-CTX-S reentrenada, para no dar pistas sobre la prueba de esa red.

## 5. Contrastes
La medida es la diferencia entre las medias del AUC de las cinco semillas. El AUC se calcula con todas las filas juntas y da medio acierto a los empates. No se promedian AUC diarios.

El intervalo se obtiene con remuestreo circular pareado por días: se ordenan los 20 días elegidos, sin contar los saltados, y en cada réplica se sortean con reemplazo diez inicios i entre 0 y 19. Cada bloque contiene los días i e (i + 1) mód 20. Se hacen 10 000 réplicas con semilla 20270116 y los mismos sorteos para todas las redes, y en cada una se recalcula el AUC. Las réplicas con una sola clase se descartan y se cuentan. Los percentiles son 1,25 y 98,75, con interpolación lineal. En lo descriptivo son 2,5 y 97,5.

Los umbrales se aplican sin redondear. Igualar el margen cumple. Un límite inferior igual a cero no cumple. Una semilla está a favor solo si su diferencia es mayor que cero.

| Contraste | Papel | Media mínima | Semillas | Intervalo |
|---|---|---|---|---|
| RG − S con los datos de RG | Principal | +0,001 | no emparejadas; se publican las diez | límite inferior del 97,5 % > 0 |
| RG − Sp con los datos de RG | Principal | +0,001 | no emparejadas; se publican las diez | límite inferior del 97,5 % > 0 |
| RG − RG-Sp | Secundario | +0,0005 | al menos 4 de 5 a favor | límite inferior del 97,5 % > 0 |
| RG − RG-S | Secundario | +0,001 | al menos 4 de 5 a favor | límite inferior del 97,5 % > 0 |

**De dónde salen los márgenes.** El de S procede del protocolo de validación. Para Sp se adopta ahora el mismo, antes de conocer su resultado: en validación esa comparación era descriptiva. Los de los secundarios proceden del desarrollo. Son una referencia de método y no equivalen a una ganancia económica. Cumplir la regla no demuestra que la ventaja sea de al menos +0,001: para eso, el límite inferior tendría que llegar a ese valor.

**Reparto del error.** El 97,5 % reparte el 5 % entre los dos contrastes de cada familia. Las dos familias responden preguntas distintas, y no se garantiza una cobertura conjunta del 95 % para los cuatro intervalos.

**Semillas.** En los principales no se emparejan, porque las redes usan números de semilla distintos y recetas distintas. En los secundarios se emparejan las semillas 101 a 105. Los intervalos miden la variación entre días con los pesos ya entrenados. No recogen toda la variación que habría al entrenar de nuevo.

**Qué permite decir cada resultado.**
- Se cumplen los dos principales: «en 20 días nuevos, RG superó a la base y al control de la tesis, entrenados con la misma información de mercado». Mide la red completa, con su diseño, tamaño, entrenamiento y longitud de historia.
- Se cumple solo uno: se dice cuál y se dice que el otro no se cumplió.
- «La atención aporta en RG» exige que se cumplan los dos secundarios. Los principales no bastan.
- No se cumple ninguno: se publica igual, con el mismo detalle.
- Ningún resultado convierte a RG en la red principal ni cambia las hipótesis.

**Lo que se espera.** Que RG supere a la base. No se sabe si superará al control. Los secundarios probablemente no se cumplan: en desarrollo fueron +0,00006 y +0,00062.

Lo descriptivo se publica con su intervalo del 95 %, sin umbral. Si falla técnicamente un modelo descriptivo, se dice y no invalida los contrastes.

## 6. Apertura
- **Una sola vez,** desde el 16/01/2027 00:00 UTC (19:00 del 15/01 en Perú), con los archivos de los días ya cerrados y sus huellas comprobadas.
- **Después de resolver la prueba del 04/12:** abierta, o declarada sin decisión por falta de días o por los filtros. Nunca antes del 16/01/2027 00:00 UTC.
- El programa se ejecuta de forma automática. Muestra y guarda medias, valores por semilla, intervalos, decisiones y conteos totales. No muestra predicciones ni resultados por día. De las predicciones guarda solo su huella. El detalle por día se podrá obtener repitiendo el cálculo cuando se hayan resuelto TS-LIF-CTX y TS-LIF-CTX-S.
- Si el programa se detiene por un fallo antes de escribir el resultado, se puede repetir solo con los mismos archivos. Corregir un error documentado no puede cambiar redes, filas, semillas ni criterios.

## 7. Relación con las otras pruebas
Comparte días con las del 04/12, A1, TS-LIF-CTX y TS-LIF-CTX-S, por lo que sus resultados no son independientes. El permiso y sus condiciones están en `ACLARACION_23-12.md`, apartado 4. Ningún resultado de esas pruebas puede cambiar esta, y ninguna decisión de esas pruebas puede usar lo visto aquí.

## 8. Límites que se declaran desde ahora
- Un solo activo, un solo horizonte y unas tres semanas, con fiestas de fin de año.
- S, Sp y RG no se entrenan igual: cada una conserva su receta. S y Sp reciben incluso más historia de 100 ms que RG.
- Los datos nuevos vienen de otro programa de grabación. Se comprobó que reproduce los datos de entrenamiento en un día de 2023, y se comprobará de nuevo antes de abrir.
- Todos los pesos se entrenaron con datos de 2023. Han pasado tres años.
