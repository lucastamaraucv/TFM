#!/bin/bash
cd C:/tscmp/sintetico_15-12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 banco_escala_k.py entrenar --tarea $1 --p $2 > C:/tscmp/out/banco_escala_15-12/log_k_$1_p$2.txt 2>&1 && echo "OK_K $1 $2 $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log || echo "FALLA_K $1 $2 $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
