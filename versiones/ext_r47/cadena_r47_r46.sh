#!/bin/bash
# Cadena sellada: UN solo responsable de lanzar las tandas y en SECUENCIA (nunca dos a la vez): primero R47 (espera por si misma el cierre de R43), y solo si R47 termina EVALUADA y sin STOP_ALL, despues la tanda sellada de R46.
# Bloqueo atomico (mkdir) para que no existan dos cadenas. Si R47 falla, se aborta o queda sin evaluar, R46 NO arranca: se deja diagnostico en cadena.log y la continuacion se decide a mano.
LOCK=/c/tscmp/out/CADENA_R47_R46.lock; B47=/c/tscmp/out/ext_r47; B46=/c/tscmp/out/ext_r46; mkdir -p $B47 $B46; CL=$B47/cadena.log
mkdir "$LOCK" 2>/dev/null || { echo "CADENA_YA_ACTIVA o bloqueo previo $LOCK (no se lanza otra)"; exit 1; }
powershell -NoProfile -ExecutionPolicy Bypass -File C:/tscmp/ext_r47/hay_activos_r46_r47.ps1 || { echo "CADENA_ABORTA $(date +%d/%m_%H:%M:%S) hay procesos R46/R47 activos" >> $CL; rmdir "$LOCK"; exit 1; }
echo "CADENA_INICIO $(date +%d/%m_%H:%M:%S)" >> $CL
bash /c/tscmp/ext_r47/ejecutar_r47_tanda.sh; RC47=$?
echo "R47_TANDA_TERMINO rc=$RC47 $(date +%d/%m_%H:%M:%S)" >> $CL
if grep -q "^TANDA_R47_EVALUADA" $B47/jobs_r47.log 2>/dev/null && [ ! -f $B47/STOP_ALL ] && powershell -NoProfile -ExecutionPolicy Bypass -File C:/tscmp/ext_r47/hay_activos_r46_r47.ps1; then
  echo "R46_LANZAMIENTO $(date +%d/%m_%H:%M:%S)" >> $CL
  bash /c/tscmp/ext_r46/ejecutar_r46_tanda.sh; RC46=$?
  echo "R46_TANDA_TERMINO rc=$RC46 $(date +%d/%m_%H:%M:%S)" >> $CL
else
  echo "R46_NO_ARRANCA_POR_R47 $(date +%d/%m_%H:%M:%S) (R47 sin evaluacion valida, STOP_ALL o procesos activos): diagnosticar y decidir a mano" >> $CL
fi
echo "CADENA_FIN $(date +%d/%m_%H:%M:%S)" >> $CL
