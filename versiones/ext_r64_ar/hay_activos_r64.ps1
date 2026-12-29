# Devuelve 1 si hay entrenamiento o evaluacion de R64 activos, 2 si falla la deteccion (cuenta como «hay procesos»); 0 si no hay ninguno.
try { $p = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.CommandLine -match 'entrenar_r64|evaluar_r64|ejecutar_r64\.sh' -and $_.ProcessId -ne $PID } } catch { exit 2 }
if ($p) { exit 1 } else { exit 0 }
