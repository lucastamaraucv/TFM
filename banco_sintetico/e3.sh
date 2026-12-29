#!/bin/bash
# $1=red $2=tarea $3=semilla. Una corrida de E3 (1 hilo). Dos intentos en total con la misma semilla aunque se relance la tanda: cada intento se registra en jobs.log ANTES de entrenar (INICIO_E3).
cd C:/tscmp/sintetico_15-12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=C:/tscmp/out/banco_memoria_sintetico/e3
mkdir -p $D
J=C:/tscmp/out/banco_escala_15-12/jobs.log
if C:/venvs/tialifms/Scripts/python.exe -B -X utf8 e3_chequea.py $1 $2 $3; then echo "OK_E3 $1 $2 $3 ya_existia $(date +%H:%M:%S)" >> $J; exit 0; fi
previos=$(grep -c "INICIO_E3 $1 $2 $3 " $J)
for intento in 1 2; do
  n=$((previos + intento))
  if [ $n -gt 2 ]; then echo "FALLA_E3 $1 $2 $3 sin_intentos_restantes $(date +%H:%M:%S)" >> $J; exit 1; fi
  echo "INICIO_E3 $1 $2 $3 intento$n $(date +%H:%M:%S)" >> $J || exit 1
  if C:/venvs/tialifms/Scripts/python.exe -B -X utf8 banco_e3.py entrenar --red $1 --tarea $2 --semilla $3 > $D/log_$1_$2_s$3_i$n.txt 2>&1 && C:/venvs/tialifms/Scripts/python.exe -B -X utf8 e3_chequea.py $1 $2 $3; then
    echo "OK_E3 $1 $2 $3 intento$n $(date +%H:%M:%S)" >> $J; exit 0
  fi
  echo "FALLA_E3 $1 $2 $3 intento$n $(date +%H:%M:%S)" >> $J
done
exit 1
