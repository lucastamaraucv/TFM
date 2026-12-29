# Resultado: ¿puede RG ser la red principal? (23/12/2026)
Días internos, 200 000 filas de desarrollo, 3 semillas, 60 épocas. Reglas fijadas antes en `00_pregunta_rg.md`. No se abrió R43 ni la prueba congelada.

| Red | Semilla 1 | Semilla 2 | Semilla 3 | Media |
|---|---|---|---|---|
| RG | 0,90302 | 0,90284 | 0,90302 | 0,90296 |
| RG-Sp (control) | 0,90298 | 0,90292 | 0,90280 | 0,90290 |
| RG-R (pesos fijos) | 0,90270 | 0,90275 | 0,90290 | 0,90278 |
| RG-B (promedio) | 0,90252 | 0,90252 | 0,90243 | 0,90249 |
| RG-S (base) | 0,90230 | 0,90234 | 0,90238 | 0,90234 |

| Contraste | Media | Favorables | Pedido | Lectura |
|---|---|---|---|---|
| RG − RG-S | +0,00062 | 3/3 | +0,001 y 3/3 | No cumple |
| RG − RG-Sp | +0,00006 | 2/3 | +0,0005 y 3/3 | No cumple |
| RG − RG-B | +0,00047 | 3/3 | +0,0005 y 3/3 | No cumple |
| RG − RG-R | +0,00018 | 3/3 | Descriptivo | — |

**Conclusión según la regla:** RG no sirve como red principal de una tesis sobre el aporte de la atención. Su AUC alta procede sobre todo de los datos de 100 ms. No se cambian los umbrales después de ver los resultados.
