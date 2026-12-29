# Diseño v2 (REGLAS CONGELADAS antes del humo): RED HÍBRIDA (TS-LIF con atención, A) mirando 5 horas atrás — 02/12/2026

Pedido del autor: aplicar la ventana de 5 horas (18 000 s) a **nuestra red híbrida con atención (A)**, no a un LSTM. Sustituye como prioridad al cribado con LSTM/GRU (`DISENO_VENTANA_LARGA_5H.md` v3, sellado pero no ejecutado salvo que el autor lo pida). Reutiliza su preparación de datos, auditorías, población y división de días. Revisión: Codex, ronda 15 (convergencia sí con los cambios de esta v2). Las reglas de coste se fijaron **sin haber visto ningún tiempo del humo de A**.

**Secuencia:** (1) estas reglas se sellan con fecha y SHA-256 antes del humo; (2) el humo solo verifica que entrena y mide tiempo; (3) después del humo y antes del entrenamiento de evaluación se registran con SHA-256 la resolución K elegida por la regla de coste, el código y los listados de filas; los pesos del humo se descartan.

## Trazabilidad (declarar)
Tercera exploración de contexto largo del 02/12 (multiescala con canales de 1 h/6 h/24 h en curso; cribado LSTM/GRU diseñado y sustituido por esta prueba a pedido del autor antes de entrenar). Se registran todas las recetas y todos los resultados, también los negativos. La prueba reservada (≥ 2024-01-15) permanece cerrada.

## Pregunta
¿Mejora la red híbrida A al clasificar la dirección a 1 s cuando, además de sus 32 s finos, puede atender a las 5 horas previas comprimidas en bloques? Esta prueba mide si **A aprovecha el contenido** del pasado largo; no aísla si la **ponderación aprendida** por la atención aporta frente a otra forma de mezclar ese pasado (eso exige otro contraste, ver «Fuera de alcance»).

## Por qué no 18 000 pasos de un segundo
La atención de A compara cada posición con todas las demás (matriz T × T con iteraciones de competencia) y cada posición pasa por neuronas TS-LIF con 6 micropasos. Con T = 32 una época tarda ≈ 260-345 s (medido). Con T = 18 032 la matriz crece ≈ 317 000 veces: inviable en este PC. Por eso las 5 h se comprimen en K bloques y **la atención de A decide a qué bloques del pasado mirar**.

## Arquitectura (mínimo cambio)
- Entrada de A = **K tokens largos + 32 s finos**, T = K + 32, 12 canales (10 rasgos + indicador largo/fino + cobertura). Mismo código de A (`brazos.hacer_red('A', T, 12)`), misma receta y bucle de entrenamiento (`entrenar_A` de la multiescala). Verificar que la implementación admite cada T candidata y que las posiciones finas atienden causalmente a los bloques largos.
- Bloques: medias de cada rasgo crudo ponderadas por segundos observados; minutos [τ − 5 h, τ) con τ = inicio de la ventana fina truncado al minuto; huecos como cobertura 0; escalador largo ajustado con el tramo de entrenamiento.
- **Sesgo de posición relativa:** se conserva el original y se declara que representa **orden de tokens**, no tiempo transcurrido; el indicador largo/fino distingue ambos tipos. Un sesgo basado en tiempo transcurrido queda para otro experimento.
- **Pérdida:** posiciones largas con máscara 0 y **excluidas también del denominador**; las 32 posiciones finas conservan sus etiquetas y los mismos pesos relativos que A con T = 32. Verificar que el logit puntuado es el del último segundo y que los bloques largos reciben gradiente a través de las posiciones finas que los consultan.
- **Parámetros:** se cuentan los entrenables para cada K; deben ser idénticos entre `con`, `sin` y `rezag` del mismo K. Difieren de A de 10 canales (codificador de 12 canales y sesgo relativo de 2T − 1 posiciones): se informa.

## Datos y población (heredados de la v3)
Panel de 291 días. Entrenamiento ≤ 2023-12-10; embargo 2023-12-11; desarrollo 2023-12-12 … 2024-01-13 dividido cronológicamente en **días de parada** (primera mitad; 8 192 filas fijas; punto de control por BCE) y **días de puntuación** (segunda mitad; AUC y decisión; todas las filas elegibles o una muestra fija de 100 000, semilla 20261202). Población común: candidatas actuales con cobertura ≥ 50 % en las 5 h y en las 5 h de 24 h antes. Listados de filas sellados.

## Variantes (mismo K, longitud, parámetros, receta, semilla 20261022 y filas)
- `con`: valores largos reales.
- `sin`: **solo los 10 valores largos escalados a cero**; se conservan indicador y cobertura (aporte del contenido por encima de la disponibilidad).
- `rezag`: valores largos de exactamente 24 h de reloj antes. **Se ejecuta siempre, después de `con` y `sin`**, como diagnóstico de **recencia** separado de la decisión primaria (misma hora del día, otro día y otro estado del mercado; la cobertura puede variar).

## Regla de decisión (cribado, no confirmación)
«El cribado prioriza el contexto largo si `A_con − A_sin` supera **0,002** de ROC-AUC en los días de puntuación y el límite inferior del IC95 pareado por días (2 000 réplicas, semilla 20261029; réplicas sin las dos clases se descartan y se cuentan) es mayor que cero. El resultado corresponde a una semilla, una resolución y la población elegible. `rezag` se informa aparte. La prueba permanece cerrada.»
Referencia descriptiva (no entra en la decisión): A de 10 canales con 32 s puntuada en las mismas filas, si existe un modelo entrenado con el mismo tramo de entrenamiento.

## Regla de coste (solo tiempo; fijada sin ver tiempos)
- t2 = duración de la **segunda época completa** (entrenamiento + paso de parada), medida con el mismo tamaño de lote, 4 hilos y el mismo alcance del cronómetro que en la evaluación; se anota la carga del PC (otros procesos en marcha).
- **Presupuesto por corrida:** peor caso 80 épocas × t2 ≤ 24 h ⇒ **t2 ≤ 1 080 s**.
- Orden: humo con K = 60 (bloques de 5 min, T = 92). Si t2(K = 60) ≤ 300 s, se mide también K = 300 (bloques de 1 min, T = 332) y se usa K = 300 solo si su t2 ≤ 1 080 s y no agota la memoria; si no, K = 60. Si t2(K = 60) > 1 080 s o agota la memoria, se pasa a K = 20 (bloques de 15 min, T = 52); si este también supera 1 080 s, se detiene y se informa como inviable con este presupuesto.
- La resolución elegida aplica a las tres variantes.

## Fuera de alcance (declarar)
Atribuir una mejora a la **ponderación aprendida** de la atención requiere comparar A con un control entrenado con la misma entrada y ruta efectiva de los bloques largos a la lectura, por ejemplo una **media causal fija también entrenada** sobre los mismos bloques (análogo a A-VALOR). Sp, que no mezcla posiciones, confundiría acceso al pasado con ponderación aprendida. Se diseñará solo si este cribado prioriza el contexto largo.
