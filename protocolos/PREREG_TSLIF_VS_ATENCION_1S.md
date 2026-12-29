# Preregistro: ¿aporta la atención? Red con atención frente a la misma red sin atención (neuronas TS-LIF), BTC a 1 segundo

Fecha de congelación: **27/11/2026, antes de ver ningún resultado de las semillas 2 y 3 ni de la réplica de la semilla 1.** Lo ya visto: el modelo 1 (semilla 20261022, datos de PostgreSQL) y la red sin atención con 8 épocas (semilla 20261022) — resultado de **desarrollo** (ΔAUC +0,0156). Lo que sigue es **réplica**, no confirmación: el corte de prueba ya se había usado con otros modelos del proyecto.

## Pregunta
¿Es el AUC de la red con atención mayor que el de la misma red sin atención en la dirección de BTC a 1 s, de forma consistente entre semillas y con ambas redes entrenadas hasta converger?

## Diseño (no se modifica tras ver resultados)
- **Datos y filas:** panel local `C:/datos_tslif/seg_fase0` (146 días), T = 32 s, 10 rasgos, objetivo = signo de d1, división 70/10/20 por días, escalado con el entrenamiento, **las mismas 100 000 filas de prueba** (29 días) para todos los brazos (reproducidas con la secuencia de sorteos del modelo 1; control: ExtraTrees y OBI reproducen su AUC a 10 decimales).
- **Brazos:** (A) red con atención (`RedTIAFix(enc_ln)` + `AtencionFix(F2)`); (S) la misma red con `Nula()` en lugar de la atención. Todo lo demás idéntico: codificador, neuronas TS-LIF, lectura, pérdida, optimizador, lote 128, 24 576 ventanas por época.
- **Entrenamiento hasta converger:** tope de 24 épocas, paciencia 3, selección por pérdida de validación (8 192 filas fijas), presupuesto 90 min. Nunca se selecciona con la prueba.
- **Semillas:** 20261022, 20262022, 20263022; las tres para ambos brazos, **todas entrenadas con el mismo cargador local** (el brazo A de la semilla 20261022 se reentrena aquí; el modelo 1 original queda como referencia).
- **Rivales (secundarios):** ExtraTrees, regresión logística, regla OBI, con la configuración del proyecto.

## Estimando primario
ΔAUC = AUC(A) − AUC(S), calculado sobre las **puntuaciones promedio de las 3 semillas** de cada brazo (ensamble por fila), en las mismas filas. Intervalo por **bootstrap por días completos** (2 000 réplicas, semilla 20261029), percentil 95 %.

## Criterio de decisión (fijado ahora)
- **«Mejora detectada con atención»** solo si se cumplen **las dos**: (1) el límite inferior del IC95 del ΔAUC del ensamble es > 0; (2) ΔAUC > 0 en **cada una de las 3 semillas**.
- Si (1) se cumple y (2) no: **«resultado inconsistente entre semillas»**.
- Si el IC incluye el 0: **«no se detectó diferencia»** (no equivale a igualdad).
- Si el ΔAUC es negativo con IC < 0: **«desventaja con atención»**.
- Relevancia práctica: se informa si el límite inferior del IC95 supera +0,005; no condiciona la decisión.

## Secundarios (descriptivos, sin ajuste)
ΔAUC de cada arm frente a ExtraTrees, logística y OBI; ΔAUC por semilla; epocas hechas y mejor época; tiempo de entrenamiento; tasas de espigas por capa (diagnóstico).

## Fuera del alcance de este preregistro
- La red oficial TS-LIF (TS-TCN): no entrena con esta receta (resultado negativo documentado aparte, no es referente de rendimiento).
- Otras escalas (1 min, 2 h, 7 d): se citan los registros existentes del proyecto; no se vuelven a ejecutar aquí.
- Confirmación en datos no usados: duelo en vivo a 1 s, pendiente de su resultado cerrado.

## Plan de análisis de resultados negativos
Se informan sin ajustes. No se repetirán entrenamientos eligiendo semillas por el resultado ni se cambiará el tope de épocas.
