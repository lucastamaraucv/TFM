# Devuelve 0 si la cadena R53/R54 esta activa (proceso cadena_r53_r54.sh), 1 si no lo esta, 2 si falla la deteccion.
try { $p = Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.CommandLine -match 'cadena_r53_r54\.sh' -and $_.CommandLine -notmatch 'Get-CimInstance' -and $_.ProcessId -ne $PID } } catch { exit 2 }
if ($p) { exit 0 } else { exit 1 }
