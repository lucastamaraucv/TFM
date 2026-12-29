# Devuelve 1 si hay entrenamiento o evaluacion de R46 o R47 activos (cualquier ejecutor suelto), 0 si no hay ninguno. Las tandas esperando no cuentan.
$p = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'entrenar_r46|evaluar_r46|entrenar_r47|evaluar_r47|ejecutar_r46\.sh|ejecutar_r47\.sh' -and $_.ProcessId -ne $PID }
if ($p) { exit 1 } else { exit 0 }
