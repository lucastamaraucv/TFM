#!/bin/bash
# $1 = red, $2 = tarea, $3 = p, $4 = semilla. Una corrida (1 hilo).
cd C:/tscmp/sintetico_15-12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 banco_escala.py entrenar --red $1 --tarea $2 --p $3 --semilla $4 > C:/tscmp/out/banco_escala_15-12/log_$1_$2_p$3_s$4.txt 2>&1 && echo "OK $1 $2 $3 $4 $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log || echo "FALLA $1 $2 $3 $4 $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
