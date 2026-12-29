# ¿Puede RG ser la red principal? Prueba 1: su propia base y su propio control (23/12/2026)

**Encargo del autor (23/12, 08:45):** analizar si RG puede ser la red principal y si gana a la TS-LIF base y al control.
**Carácter.** Exploratorio. Solo días internos: entrenar ≤ 19/11/2023, desarrollo 21/11 a 10/12/2023 (200 000 filas). No se puntúa R43 (gastada para RG) ni la prueba congelada (≥ 15/01/2024), que tampoco se abre en crudo. No cambia el Hito 3 ni los protocolos sellados.

**Por qué hace falta.** S y Sp de la tesis ven 10 rasgos. Comparar RG con ellas mezcla red y datos. La base y el control tienen que ver LOS MISMOS datos que RG.

| Red | Qué cambia respecto de RG |
|---|---|
| RG | Nada |
| RG-S (base) | Sin atención ni perillas: solo el último estado de cada memoria TS-LIF |
| RG-Sp (control) | En lugar de la atención, un bloque denso TS-LIF que ve el último estado y el contexto, sin mirar los pasos anteriores. Mismas perillas y casi los mismos parámetros |
| RG-B | La atención promedia los 32 pasos por igual |
| RG-R | Pesos temporales fijos aprendidos |

**Receta.** La de `ext_micro/entrenar_micro.py`: 60 épocas, tasa 0,002, gana la EMA final, semillas 1, 2 y 3. RG semilla 1 ya existe (p8L, 0,90302) y se reutiliza.

**Lectura fijada antes de entrenar.** Media de 3 semillas y signo por semilla:
- RG − RG-S ≥ +0,001 y 3/3: la atención aporta sobre la base.
- RG − RG-Sp ≥ +0,0005 y 3/3: aporta sobre el control.
- RG − RG-B ≥ +0,0005 y 3/3: aporta sobre promediar.
- RG − RG-R: ya fue −0,00009 en R43 (1/3). Se repite solo como descripción.

Si fallan RG-S o RG-Sp, RG no sirve como red principal de una tesis sobre el aporte de la atención, aunque su AUC sea alta. Si pasan, se propone al autor y al tutor el paso siguiente (confirmación).
