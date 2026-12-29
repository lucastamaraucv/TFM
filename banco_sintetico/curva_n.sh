#!/bin/bash
# $1=red $2=p $3=semilla. Una corrida (1 hilo) de la curva de tamaño de muestra.
cd C:/tscmp/sintetico_15-12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p C:/tscmp/out/banco_escala_15-12/curva_n
J=C:/tscmp/out/banco_escala_15-12/jobs.log
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 banco_escala_n.py entrenar --red $1 --tarea posicional --p $2 --semilla $3 > C:/tscmp/out/banco_escala_15-12/curva_n/log_$1_p$2_s$3.txt 2>&1 && echo "OK_N $1 $2 $3 $(date +%H:%M:%S)" >> $J || echo "FALLA_N $1 $2 $3 $(date +%H:%M:%S)" >> $J
