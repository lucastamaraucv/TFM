# Devuelve codigo 1 si hay algun proceso de entrenamiento o evaluacion de R43 activo; 0 si no hay ninguno.
$p = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'entrenar_r43|evaluar_r43|repro_r43|ejecutar_r43' -and $_.ProcessId -ne $PID }
if ($p) { exit 1 } else { exit 0 }
