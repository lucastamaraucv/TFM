# Protocolo del walk-forward ligero (registrado el 30/11/2026, ANTES de entrenar los pliegues F1 y F2 y de puntuar cualquier prueba nueva)

**Motivo.** El tutor recomienda un walk-forward ligero de 3 o 4 pliegues de ventana expansiva, al menos para A, S y Sp. Análisis histórico y descriptivo; no sustituye a V2, V3 ni V5 y no tiene umbral de decisión.

**Pliegues (índices de día sobre los 146 días válidos; bloques de prueba disjuntos de 29 días; validación de 15 días inmediatamente anterior; entrenamiento = todo lo anterior).**
| Pliegue | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| F1 | idx 0–43 (44 d, 16/05/2023–10/08/2023) | idx 44–58 (12/08/2023–09/09/2023) | idx 59–87 (11/09/2023–06/11/2023) |
| F2 | idx 0–72 (73 d, 16/05/2023–07/10/2023) | idx 73–87 (09/10/2023–06/11/2023) | idx 88–116 (08/11/2023–13/01/2024) |
| F3 | idx 0–101 (102 d) | idx 102–116 | idx 117–145 (15/01/2024–29/03/2024) |
Todos los huecos de calendario entre tramos son de 2 días (un día sin usar), igual que en V2. Ninguna ventana cruza días. Fuente: wf_info_pliegues.json.

**F3** es el corte actual de V2. No se reentrena: se reutilizan las redes A, S y Sp de semilla 20261022 (pesos con hash en PESOS_CONGELADOS_SHA256.txt) y sus 100 000 filas de prueba (modelo1_test.npz).

**F1 y F2.** Se entrenan A, S y Sp con la semilla 20261022 y la tubería de V2 (entrenar_brazo.py): escalado ajustado solo con el entrenamiento del pliegue y recorte a ±10; 8 192 filas fijas de validación del pliegue (sorteo con la semilla 20261022 de la configuración); 24 576 ventanas por época; mínimo 24 épocas, paciencia 10 (mejora material de 1e-4 en BCE), tope 80; selección de la época por BCE de validación mínima; mismo orden de ventanas para A, S y Sp. Código: wf_entrenar.py.

**Prueba de F1 y F2.** 100 000 filas elegibles del bloque de prueba del pliegue, sorteo reproducible (semilla 20261130, orden ascendente), idénticas para A, S y Sp. No se mira ninguna prueba antes de terminar los seis entrenamientos.

**Análisis fijado (no se cambia tras ver resultados).** AUC de prueba por modelo y pliegue; ΔAUC A−S y A−Sp por pliegue con IC95 por bootstrap pareado por días (10 000 réplicas, semilla 20261130); media descriptiva de los tres ΔAUC, sin intervalo conjunto. Sin umbral ni decisión. Para F3 con una semilla se muestra aparte el ensamble de cinco semillas de V2.

**Limitaciones declaradas.** Una semilla por modelo: describe consistencia entre cortes, no estabilidad entre semillas. Los bloques de prueba son disjuntos, pero los entrenamientos se solapan y F1 y F2 contienen fechas usadas en el desarrollo previo del proyecto. El corte de F3 y sus resultados ya eran conocidos.

**Contingencia.** Si una red no cierra (corte del equipo), se reanuda desde su punto de control (se guarda uno por época); no se cambian reglas. Si faltan filas elegibles, se usan todas las disponibles y se declara.
