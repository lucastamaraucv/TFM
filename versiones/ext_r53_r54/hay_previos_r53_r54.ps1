# Devuelve 1 si queda algun proceso de las campanas previas (R43, R46, R47 o su cadena) activo, 2 si falla la deteccion (cuenta como «hay procesos»: no se arranca); 0 si no queda ninguno.
try { $p = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.CommandLine -match 'entrenar_r43|evaluar_r43|repro_r43|ejecutar_r43|entrenar_r46|evaluar_r46|entrenar_r47|evaluar_r47|ejecutar_r46|ejecutar_r47|cadena_r47_r46' -and $_.ProcessId -ne $PID } } catch { exit 2 }
if ($p) { exit 1 } else { exit 0 }
