# Devuelve 1 si hay entrenamiento, diagnostico o evaluacion de R77 activos, 2 si falla la deteccion (cuenta como «hay procesos»); 0 si no hay ninguno.
try { $p = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.CommandLine -match 'entrenar_r77|evaluar_r77|d1_r77|ejecutar_r77\.sh' -and $_.ProcessId -ne $PID } } catch { exit 2 }
if ($p) { exit 1 } else { exit 0 }
