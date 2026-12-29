# Devuelve 1 si hay entrenamiento o evaluacion de R53/R54 activos, 2 si falla la deteccion (cuenta como «hay procesos»: no se arranca); 0 si no hay ninguno.
try { $p = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.CommandLine -match 'entrenar_r53_r54|evaluar_r53_r54|ejecutar_r53_r54\.sh' -and $_.ProcessId -ne $PID } } catch { exit 2 }
if ($p) { exit 1 } else { exit 0 }
