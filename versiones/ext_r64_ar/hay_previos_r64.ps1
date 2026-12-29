# Devuelve 1 si queda algun proceso de campanas previas (R43, R46, R47, R53/R54 o sus cadenas) activo, 2 si falla la deteccion; 0 si no queda ninguno.
try { $p = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.CommandLine -match 'entrenar_r43|evaluar_r43|repro_r43|ejecutar_r43|entrenar_r46|evaluar_r46|entrenar_r47|evaluar_r47|ejecutar_r46|ejecutar_r47|cadena_r47_r46|entrenar_r53_r54|evaluar_r53_r54|ejecutar_r53_r54|cadena_r53_r54' -and $_.ProcessId -ne $PID } } catch { exit 2 }
if ($p) { exit 1 } else { exit 0 }
