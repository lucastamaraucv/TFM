#!/bin/bash
# $1=config $2=tarea $3=p $4=semilla $5=pasos. Una corrida (1 hilo) de la prueba de número de cabezas; si falla se repite UNA vez con la misma semilla.
cd C:/tscmp/sintetico_15-12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p C:/tscmp/out/banco_escala_15-12/cabezas
J=C:/tscmp/out/banco_escala_15-12/jobs.log
for intento in 1 2; do
  if C:/venvs/tialifms/Scripts/python.exe -B -X utf8 banco_cabezas.py entrenar --config $1 --tarea $2 --p $3 --semilla $4 --pasos $5 > C:/tscmp/out/banco_escala_15-12/cabezas/log_$1_$2_p$3_s$4_i$intento.txt 2>&1; then
    echo "OK_CAB $1 $2 $3 $4 intento$intento $(date +%H:%M:%S)" >> $J; exit 0
  fi
  echo "FALLA_CAB $1 $2 $3 $4 intento$intento $(date +%H:%M:%S)" >> $J
done
exit 1
