# Diseño v3 (REGLAS CONGELADAS antes del humo): ventana larga de 5 horas (cribado exploratorio de información, solo desarrollo) — 02/12/2026

Orquesta: Claude Code (Opus 5.5). Implementa y ejecuta: agente Sonnet 5.5. Revisa: Codex (rondas 13-14: correcciones incorporadas; convergencia sí). **Secuencia:** (1) estas reglas se fijan y fechan con SHA-256 ANTES del humo; (2) el humo solo mide tiempo y verifica que entrena; (3) después del humo y ANTES del entrenamiento de evaluación se registra con SHA-256 la resolución elegida (1 min o 5 min, solo por tiempo), el código y los listados de filas.

## Trazabilidad (declarar)
Es la **segunda exploración de contexto largo del día**, decidida conociendo la prueba multiescala en curso (medias de 1 h/6 h/24 h como canales; ≈ +0,001 de AUC, bajo su regla). Se registran ambas recetas y todos los resultados, también los negativos. Un resultado favorable solo habilita diseñar una prueba con atención y datos reservados; uno desfavorable cierra este cribado con esta representación y este presupuesto.

## Pregunta
¿Aportan información para clasificar la dirección a 1 s (condicionada a que el precio medio cambie) las medias por minuto de las **5 horas previas** a la ventana de 32 s?

## Datos y tramos
Panel de 291 días (`cargar_todo` de `C:\tscmp\src\multiescala_contexto.py`). Entrenamiento ≤ 2023-12-10; embargo 2023-12-11; **desarrollo** = 2023-12-12 … 2024-01-13, dividido cronológicamente por días: **días de parada** (primera mitad de los días de desarrollo con filas elegibles; elección del punto de control por BCE) y **días de puntuación** (segunda mitad; AUC y decisión). La prueba (≥ 2024-01-15) **no se abre**.

## Entrada
- **Fina:** 32 s × 10 rasgos, escalado ajustado con entrenamiento, recorte ±10, NaN → 0.
- **Larga:** 300 tokens de 1 min. F = instante del primer segundo de la ventana fina (T − 31 s, UTC); τ = ⌊F⌋ al minuto; tokens = minutos [τ − 300 min, τ). Comprobar que el final del último minuto usado sea ≤ F. Token = media de cada rasgo crudo sobre los segundos observados del minuto (ignorando no finitos) + cobertura = segundos observados / 60. Huecos de calendario se conservan como huecos (cobertura 0), no se rellenan. Escalador largo ajustado con los **minutos únicos del tramo de entrenamiento**, aplicado igual a `con` y `rezag`; recorte ±10; NaN → 0.
- **Secuencia:** 300 largos + 32 finos = 332 pasos, 12 canales (10 valores + indicador largo/fino + cobertura).

## Elegibilidad (fijada antes del humo)
Candidatas actuales (ventana fina completa y cambio no nulo) **y** cobertura ≥ 50 % de los 18 000 s en la ventana de 5 h **y** en la ventana de 24 h antes. **Una sola población (la intersección) para las tres variantes.** Listado de filas por tramo congelado (días y clases registrados); se publican filas y días perdidos. Parada: 8 192 filas fijas sorteadas de los días de parada. Puntuación: todas las filas elegibles de los días de puntuación (o una muestra fija de 100 000 si superan esa cifra, semilla 20261202). En el bootstrap, una réplica sin las dos clases se descarta y se cuenta.

## Variantes (mismos parámetros y longitud)
- `con`: valores largos reales.
- `sin`: **solo los 10 valores largos escalados a cero**; se conservan el indicador largo/fino y la cobertura real (mide el contenido por encima de la disponibilidad).
- `rezag`: valores largos de exactamente 24 h de reloj antes (control de **recencia**: misma hora del día, otro día y otro estado del mercado; la cobertura puede variar).

## Modelos
LSTM (oculto 48) y GRU (TSRNN, oculto 42) de `comparadores.py` con 12 canales; receta de la multiescala (AdamW T2.LR/T2.WD, recorte, mínimo 24, paciencia 10, mejora 1e-4, tope 80, semilla 20261022, sorteo semilla + 11, 4 hilos).
**Referente sin red (ExtraTrees pareado):** brazo A = resumen de la ventana fina (40 rasgos: última fila, media, desviación y última − primera de cada rasgo, `resumen_ventanas`); brazo B = A + 30 resúmenes causales de las 5 h (por rasgo: media de las 5 h, media de la última hora, desviación de las medias por minuto). Ambos brazos se entrenan sobre **las mismas filas de entrenamiento** y se puntúan sobre las mismas filas de puntuación; hiperparámetros y tamaño de muestra de entrenamiento iguales a los de ExtraTrees del TFM (`C:\tscmp\v5\paso8_et_semillas.py`), fijados antes de evaluar; una semilla.

## Regla de decisión (fijada antes de entrenar; cribado, no confirmación)
- **Priorización:** ΔAUC de puntuación (con − sin) > 0,002 en **LSTM y GRU**.
- **Señal consistente dentro del cribado:** además, límite inferior del IC95 (bootstrap pareado por días, 2 000 réplicas, semilla 20261029) > 0 en ambos y en (con − rezag) del LSTM.
- ExtraTrees B − A se informa con su IC y se interpreta así: si mejora → la representación contiene información aprovechable sin red recurrente; si solo mejoran las recurrentes → la mejora se observó en las recurrentes con las representaciones probadas (ExtraTrees recibe otros resúmenes, así que el contraste no separa arquitectura de representación); si ninguno → la conclusión se limita a estas representaciones.
- Si falla, se informa qué condición falló. Una semilla deja abierta la variabilidad del entrenamiento.

## Regla de respaldo por coste (solo tiempo)
Humo = 2 épocas solo de entrenamiento (sin consultar métricas de puntuación) para LSTM y GRU (`con`). Si cualquiera supera **300 s en la segunda época completa**, todas las variantes y modelos pasan a bloques de 5 min (60 tokens, medias ponderadas por segundos observados), se descartan los pesos del humo y se reinicia. Si con 5 min también supera 300 s, se detiene y se reporta inviable con este presupuesto.

## Auditorías antes de entrenar
1. Causalidad: (a) tramo eventos → malla de un segundo: se remite a la auditoría de fuga desde los eventos brutos hasta los rasgos, que cubre esta misma tubería (`codigo\cloud\seg_fase0.py` y los npz del panel; anexo de causalidad del Hito 1); (b) tramo malla → tokens: truncar la malla en F y recalcular los tokens con el escalador congelado → diferencia 0; final del último minuto usado ≤ F en todas las filas; `rezag` desplazado exactamente 24 h de reloj, no por posiciones.
2. Parámetros idénticos entre variantes.
3. Listado de filas congelado con su SHA-256.
