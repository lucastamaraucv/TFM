#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "R18_INICIO $(date +%H:%M:%S)" >> $J
( for r in atencion control base; do for tp in "lejano 0.80" "tramo11 0.80" "posicional 0.80" "posicional 0.55" "paridad2 1.00"; do for s in 20269002 20269003; do echo "$r $tp $s"; done; done; done ) | xargs -P 10 -L 1 bash C:/tscmp/sintetico_15-12/correr_una_s.sh
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 C:/tscmp/sintetico_15-12/banco_escala.py resumen > C:/tscmp/out/banco_escala_15-12/resumen_stdout.txt 2>&1
echo "R18_FIN $(date +%H:%M:%S)" >> $J
