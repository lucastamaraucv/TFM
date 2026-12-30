# TFM

Código, protocolos y resultados del trabajo de fin de máster **«Evaluación de la atención en una red espigante de segmentos temporales para clasificar la dirección de Bitcoin a un segundo»** (Máster en Inteligencia Artificial, Universidad Internacional de Valencia). Autor: Lucas Ivan Tamara Trejo.

Aquí están los programas de los experimentos, los protocolos con sus sumas de verificación SHA-256 y los resultados. No se incluyen los datos de mercado, los pesos de las redes ni el texto de la memoria.

## Qué contiene

| Carpeta | Contenido |
|---|---|
| `src/` | Red con atención, red base, red de control, comparadores y evaluación del análisis principal |
| `codigo/` | Módulos que usa `src/`: cálculo de rasgos, modelo con atención y grabador de datos |
| `dias_intercalados/` | Preparación y evaluación de los días intercalados, con la prueba de truncamiento |
| `banco_sintetico/` | Pruebas con datos sintéticos |
| `versiones/` | Versiones posteriores de la red y sus comprobaciones |
| `datos_100ms/` | Grabador y lector de los datos cada 100 milisegundos |
| `prueba_dias_nuevos/` | Reglas y programas de las pruebas con días nuevos, fijados antes de abrir los datos |
| `protocolos/` | Protocolos del análisis principal y sus sumas |
| `resultados/` | Resultados en JSON, CSV y Markdown |
| `trabajo_previo_TS-LIF/` | Archivos del trabajo previo del autor que se citan en los Anexos A y B de la memoria |

## Nombres de la memoria y del código

| Nombre en la memoria | Nombre en el código | Dónde está |
|---|---|---|
| Red con atención | `A` | `src/brazos.py`, `codigo/cloud/tia1s_modelo.py` |
| Red base sin atención | `S` | `src/brazos.py` |
| Red de control | `Sp` | `src/brazos.py` |
| Red de doble memoria | `RG` | `versiones/ext_micro/red_micro.py` |
| Su copia con pesos fijos, su control, su variante que promedia el pasado y su variante sin atención | `RG-R`, `RG-Sp`, `RG-B`, `RG-S` | `versiones/ext_micro/`, `versiones/ext_rg_tesis/` |
| Red de una sola memoria | `TS-LIF-CTX-S` o `CS` | `versiones/ext_cs/` |
| Versión anterior a esa red | `TS-LIF-CTX` | `versiones/ext_ctx/` |

## Dónde comprobar cada resultado

| Parte de la memoria | Archivos |
|---|---|
| Análisis principal: 58 días de prueba, 200 000 filas y cinco semillas | `resultados/prueba_ampliada/` |
| Árboles de gradiente, LSTM y GRU en esas filas | `resultados/comparadores_en_prueba/` |
| Red de doble memoria en los 58 días de prueba | `versiones/ext_prueba58/`, `resultados/ext_prueba58/RESULTADO.json` |
| Red de doble memoria en 84 días de 2023 | `versiones/ext_rg_tiempo/`, `resultados/ext_rg_tiempo/` |
| Datos sintéticos | `banco_sintetico/`, `resultados/banco_escala_15-12/` |
| Evaluación con datos grabados en vivo | `resultados/evaluacion_en_vivo_2026/` |

## Cómo comprobar las sumas

```
sha256sum -c MANIFIESTO_SHA256.txt
sha256sum protocolos/comparadores_en_prueba/PROTOCOLO_COMPARADORES_EN_PRUEBA.md src/comparadores_prueba.py
```

Las dos últimas deben ser `424eb704984d347ac15cef042ff80b11b12734779bdf492c2181d4ee2fccd484` y `1fe4c542fbb73800bea4aec655af865ea723ae0414b84038974c353ce0780486`, las que se registraron antes de entrenar los comparadores.

## Qué hay que saber antes de usarlo

- **Datos.** Son las mejores cotizaciones y las operaciones agregadas del contrato perpetuo BTCUSDT de Binance, del 16/05/2023 al 30/03/2024, que publica data.binance.vision, y una grabación propia posterior.
- **Rutas.** El código usa las rutas de la PC del autor (`C:/tscmp`, `C:/datos_tslif`). Para repetir un experimento hay que adaptarlas. Las carpetas `versiones/ext_...` estaban directamente en `C:/tscmp`, `dias_intercalados` era `C:/tscmp/v5` y `banco_sintetico` era `C:/tscmp/sintetico_15-12`.
- **Archivos cambiados.** 35 archivos no son idénticos a su original. `CAMBIOS_EN_LA_COPIA.csv` indica cuáles, qué se cambió y las dos sumas. En unos se quitó una ruta personal, en uno la conexión a la base de datos lee ahora la clave de una variable de entorno, y en los demás se cambió por «revisión», solo en comentarios, el nombre de la herramienta de inteligencia artificial que revisó el código.
- **Archivos que faltan.** 82 archivos, casi todos de las versiones posteriores (protocolos, registros y algunos programas), están pendientes de publicar. `PENDIENTES_DE_PUBLICAR.txt` tiene la lista con sus sumas. Sin ellos no se pueden ejecutar todas esas versiones.
- **Asistentes de inteligencia artificial.** Su uso se declara en el Anexo J de la memoria.
- **Base de datos.** La clave se lee de la variable de entorno `PGPASSWORD`.
- **Código de terceros.** La neurona TS-LIF es de Feng et al. (2025). Su código oficial no se redistribuye, y `seqsnn_oficial_diferencias/` indica qué se cambió.
- **Prueba con días nuevos.** La de la red de doble memoria no se abre antes del 16/01/2027.
- **Licencia.** Todavía sin definir.
