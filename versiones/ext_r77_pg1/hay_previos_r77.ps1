# Devuelve 1 si queda algun ENTRENAMIENTO o EVALUACION de campanas previas activo (R43, R46, R47, R53/R54, R64; y la cadena R47->R46 hasta que termine), 2 si falla la deteccion; 0 si no queda ninguno.
# Las cadenas R53/R54 y R64 EN ESPERA no cuentan (solo esperan; R64 sigue esperando a R53/R54 durante toda R77).
try { $p = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.CommandLine -match 'entrenar_r43|evaluar_r43|repro_r43|ejecutar_r43|entrenar_r46|evaluar_r46|entrenar_r47|evaluar_r47|ejecutar_r46|ejecutar_r47|cadena_r47_r46|entrenar_r53_r54|evaluar_r53_r54|ejecutar_r53_r54|entrenar_r64|evaluar_r64|ejecutar_r64' -and $_.ProcessId -ne $PID } } catch { exit 2 }
if ($p) { exit 1 } else { exit 0 }
