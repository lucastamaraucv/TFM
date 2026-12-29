# Protocolo de cohorte nueva

La grabación se reanudó el 04/12/2026 a las 12:06 en Perú. La fuente es la tabla btc_cloud.vivo_fut_rasgos_1s del grabador tia1s_grabador.py. Solo podrán entrar filas con t_ms desde 2026-12-04T17:06:44Z, inclusive. Los días del 22/10 al 04/11 y del 30/11 al 01/12 quedan en la evaluación descriptiva previa. El registro se fija antes de consultar precios, rasgos o resultados de la cohorte nueva.

## Apertura y cobertura

Los días son UTC. Se excluye el 04/12 por ser parcial. Se abre una sola vez al cierre del cuadragésimo día completo y válido, como pronto el 14/01/2027 a las 00:00 UTC. El límite es el 16/01/2027 a las 00:00 UTC, antes del Hito 3 del 18/01. Para contar los días antes de abrir solo se consultarán marcas de tiempo, el indicador de validez y conteos, sin precios, valores de rasgos, clases ni AUC. Un día completo y válido es un día ya transcurrido con al menos 77 760 segundos distintos registrados (90 % de 86 400) y al menos una ventana contigua con indicador de etiqueta válida. El 90 % es un mínimo operativo para limitar la mezcla con jornadas de grabación parcial. Se excluyen jornadas por debajo de ese mínimo. Si al límite faltan días válidos o no se pueden verificar, se informa la cobertura y se difiere el contraste principal. Al abrir se informa cuántos días quedan con filas elegibles. Si quedan menos de 40, el contraste principal sigue sin decisión.

## Filas y modelos

Se usan todos los segundos elegibles en común. La ventana exige 32 segundos exactos y consecutivos del mismo día, sin imputar huecos. Se descartan ventanas que atraviesen un hueco, un cambio de día o un segundo duplicado. Se requiere etiqueta válida, cambio siguiente finito y distinto de cero y los diez rasgos finitos en toda la ventana. El segundo que define la etiqueta debe estar registrado, ser consecutivo y pertenecer al mismo día y a la cohorte. Se documentan por día los recuentos de cobertura, exclusiones, filas finales, subidas y bajadas. Se aplica a cada modelo su escalado histórico guardado y recorte a ±10. Se congelan las cinco semillas de cada red y se promedian sus probabilidades por fila antes de calcular el AUC, sin reentrenar.

| Red | Semilla | Carpeta bajo C:/tscmp/out/todos | SHA256 de pesos.pt | SHA256 de escalado.npz |
|---|---|---|---|---|
| La red con atención | 20261022 | A_s20261022 | e89a1895c4bcc330d48476a29a21ca461e3bab5f571e8ffefb6fc73de12ab0d7 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red con atención | 20262022 | A_s20262022 | 04c18cfe45347497ffe2196d3f1631abbac62680b3521c86366686eaf1a6c305 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red con atención | 20263022 | A_s20263022 | e62fa5cb2487bd4c3fafbb8abec7e8fc23365608e9d234b32d38f7aece89db39 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red con atención | 20264022 | A_s20264022 | 988339918d43bd1d5f7f1af621e0da63a7c55c535e38dbbf268beac1ca7f1350 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red con atención | 20265022 | A_s20265022 | eaa9dccf15f23b6dc20e5ea6753f668bd84e468340a6681ae8a396b1f24dc287 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red base | 20261022 | S_s20261022 | 5a733e1b844640c97a4f2d74228b9453f7b45527eb88d8b058ca6188245a935f | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red base | 20262022 | S_s20262022 | 15c85e5af7dcb70f5442414a262c940a7ad1941998849306867dc8dd79564099 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red base | 20263022 | S_s20263022 | f679b3f690f50618c6943f5e2b49bd8bf84e46cbce7875af4a504cbaf1d948c6 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red base | 20264022 | S_s20264022 | f904c5358de879542d3509fe5811cd4f53332338672a25030a6100fbbb17ecd0 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red base | 20265022 | S_s20265022 | db6f23695704903ea3bc5c031f641234242534306767e8df2ff87afce7295e99 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red de control | 20261022 | Sp_s20261022 | ef1c13a4bd8843a74f5c78e227a0d5273d707863e7c726c3d9e046ad03c2ff72 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red de control | 20262022 | Sp_s20262022 | 1e10ce123d837990d9ce3374e988d8acddefe44076aeec7ecec9431677e10158 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red de control | 20263022 | Sp_s20263022 | 567029000a43d8600d746388fb5bf90d3e240fb230cb07855867eb55cbd13597 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red de control | 20264022 | Sp_s20264022 | 6869c2dc61106c8f78425e15feed3078706c96e18cd09fbb794ba0be0bf42e1d | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |
| La red de control | 20265022 | Sp_s20265022 | de6a2df7875352ce4040aa8b0a6dbe8353baf4d2b92ea4b018a97a51a848aa73 | af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0 |

## Contraste e informe

El contraste principal es la diferencia de AUC de la red con atención menos la red de control. El margen ±0,001 se fija como referencia contextual: su semiancho es aproximadamente tres veces el ancho de 0,00034 del intervalo histórico por días en 58 días de prueba (C:/tscmp/out/todos/TODOS_RESULTADO.json). Este criterio limita qué diferencia se tratará como pequeña en esta cohorte. Carece de una calibración externa de utilidad.

El intervalo del 95 % se calcula con 2 000 remuestreos pareados por días completos con reemplazo y semilla 20261029. Se descartan y cuentan réplicas de una sola clase. Hay equivalencia si todo el intervalo queda estrictamente dentro de ±0,001. Si todo queda por encima de +0,001 favorece a la red con atención. Si todo queda por debajo de −0,001 favorece a la red de control. Los demás casos, incluidos los límites exactos, se informan como no concluyentes.

Se presentan, con lectura exploratoria y sin decisiones por subgrupo, bloques de siete días UTC anclados el 05/12/2026 y terciles de volatilidad diaria. La volatilidad es la raíz de la suma de cuadrados de los retornos logarítmicos del precio medio ya guardado en mid, usando pares observados consecutivos de un segundo dentro de cada día incluido, sin atravesar huecos. Los terciles se asignan por orden de volatilidad entre días y se desempata por fecha. Se informan cobertura, fechas, cortes de volatilidad, filas, clases, AUC y diferencias frente a la base y al control, con los intervalos globales correspondientes y el resultado del contraste principal aunque no favorezca a la red con atención. Se señala cualquier grupo de una sola clase. Se guardan huellas de las filas y de las salidas.

El puntuador retrospectivo src/puntuar_vivo_offline.py orienta la carga y la inferencia, pero su modo actual carga toda la tabla y usa pesos de la comparación anterior. Antes de abrir se necesita una adaptación que filtre en origen, compruebe la cobertura y los sellos y puntúe las quince redes especificadas aquí.
