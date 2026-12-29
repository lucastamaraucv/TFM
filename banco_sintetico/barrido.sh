#!/bin/bash
# $1=config $2=tarea $3=p $4=semilla. Una corrida del barrido (1 hilo); si falla o el resultado no es válido se repite UNA vez con la misma semilla.
cd C:/tscmp/sintetico_15-12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p C:/tscmp/out/banco_escala_15-12/barrido
J=C:/tscmp/out/banco_escala_15-12/jobs.log
previos=$(grep -c "FALLA_BARRIDO $1 $2 $3 $4 " $J)
for intento in 1 2; do
  if [ $((previos + intento)) -gt 2 ]; then echo "FALLA_BARRIDO $1 $2 $3 $4 sin_intentos_restantes $(date +%H:%M:%S)" >> $J; exit 1; fi
  if C:/venvs/tialifms/Scripts/python.exe -B -X utf8 banco_barrido.py entrenar --config $1 --tarea $2 --p $3 --semilla $4 > C:/tscmp/out/banco_escala_15-12/barrido/log_$1_$2_p$3_s$4_i$intento.txt 2>&1 && C:/venvs/tialifms/Scripts/python.exe -B -X utf8 barrido_chequea.py $1 $2 $3 $4; then
    echo "OK_BARRIDO $1 $2 $3 $4 intento$intento $(date +%H:%M:%S)" >> $J; exit 0
  fi
  echo "FALLA_BARRIDO $1 $2 $3 $4 intento$intento $(date +%H:%M:%S)" >> $J
done
exit 1
