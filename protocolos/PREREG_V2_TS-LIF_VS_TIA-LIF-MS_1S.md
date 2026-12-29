# Preregistro v2 (sustituye a PREREG_TSLIF_VS_ATENCION_1S.md): TS-LIF frente a TIA-LIF-MS, BTC a 1 segundo

Congelado el **27/11/2026 antes de ver ningún resultado de prueba de las semillas nuevas ni de los brazos de control.** Incorpora las enmiendas del plan de revisión (`PLAN_PRUEBA_SUPERIORIDAD_ATENCION.md`).

## Resultados ya vistos antes de congelar (se declaran)
Semilla 20261022, filas de prueba fijas (100 000 filas, 29 días): TIA-LIF-MS (modelo 1, datos de PostgreSQL) 0,8177; TS-LIF base con 8 épocas 0,8021 (Δ +0,0156); con 24 épocas, todavía mejorando, 0,8123 (Δ +0,0054 [+0,0038; +0,0068]). Esto es **desarrollo**. Lo que sigue es una **réplica histórica**, no una confirmación: el corte de prueba ya se había usado con otros modelos del proyecto.

## Brazos (nombres reales)
- **A = TIA-LIF-MS:** neuronas TS-LIF con atención sobre potenciales de membrana (11 382 parámetros).
- **S = TS-LIF (base):** la misma red con la atención anulada (6 710 parámetros): neuronas TS-LIF, mismo codificador, lectura y compuerta.
- **Sp = TS-LIF ampliada (control de capacidad):** S + un bloque denso por posición con neuronas TS-LIF en el lugar de la atención, sin mezclar posiciones (10 918 parámetros = 95,9 % de A; tolerancia ±5 %).
- La red oficial de Feng et al. (TS-TCN) no entrena con esta tarea (AUC 0,5000); queda como diagnóstico, no como referente.

## Diseño
Panel local de 146 días, T = 32 s, 10 rasgos, objetivo = signo de d1; división 70/10/20 por días; escalado con el entrenamiento; **validación fija de 8 192 filas (las del modelo 1)**; **las mismas 100 000 filas de prueba para todos los brazos**. Lote 128, 24 576 ventanas por época, AdamW (lr 1e-3, wd 1e-2), la misma pérdida y recorte de gradiente para los tres brazos. Para una misma semilla, A, S y Sp ven el mismo orden de ventanas (diseño pareado). Cinco semillas: 20261022, 20262022, 20263022, 20264022, 20265022, todas entrenadas con el mismo cargador local.

**Parada:** mínimo 24 épocas, paciencia 10 (mejora material = BCE de validación menor en ≥ 1e-4 que en la última mejora material), tope 80 épocas. Punto de control = BCE de validación mínima exacta (empate: la primera). Si un brazo llega al tope sin cumplir la paciencia, **no se acredita estabilización** y la conclusión se limita al presupuesto probado. Nunca se selecciona con la prueba.

## Estimando primario
ΔAUC = AUC(A) − AUC(S) del **promedio de probabilidades por fila** de las 5 semillas (ensamble de cada brazo), en las mismas filas. Bootstrap por **días completos**, **10 000 réplicas**, semilla 20261029, IC95 por percentiles. Sensibilidad: bootstrap por bloques contiguos de 7 días.

## Criterio de decisión (fijado ahora)
- **Mejora detectada con TIA-LIF-MS frente a TS-LIF base:** (1) límite inferior del IC95 del ensamble > 0, **y** (2) ΔAUC > 0 en al menos 4 de 5 semillas y ninguna con ΔAUC ≤ −0,005, **y** (3) la sensibilidad por bloques de 7 días no cambia el sentido (IC sigue > 0).
- **Atribuible al mecanismo más allá de la capacidad:** además, A − Sp con el mismo criterio. Se evalúa solo si pasa A − S.
- IC95 incluye 0: «no se detectó diferencia» (no equivale a igualdad).
- IC95 positivo sin consistencia o sensible al remuestreo: «favoreció a TIA-LIF-MS con evidencia sensible a [semillas / remuestreo]».
- IC95 negativo: «TIA-LIF-MS obtuvo menor AUC».
- Algún brazo (S o Sp) sin estabilizar al tope: «bajo el presupuesto probado, se observó [resultado]; la comparación con una base estabilizada sigue abierta».
- Ventaja prácticamente relevante solo si el límite inferior supera +0,005.
- ExtraTrees, regresión logística y regla OBI: **descriptivos**, sin contraste.

## Fuera de alcance
Otras escalas (1 min, 2 h, 7 d): se citan los registros del proyecto. Confirmación en datos no usados: requiere una cohorte inédita con A, S y Sp congelados en los mismos instantes (protocolo aparte).

## Límite declarado: «ganador afinado»
Los hiperparámetros de A fueron elegidos por el autor durante muchos experimentos previos; S y Sp heredan esa receta sin búsqueda propia. Si se hiciera una búsqueda simétrica nueva, daría igual número de configuraciones a cada brazo. Esta prueba no la hace.

## Resultados negativos
Se informan sin cambios. No se cambian topes, semillas ni reglas tras ver la prueba.
