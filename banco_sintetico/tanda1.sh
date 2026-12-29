#!/bin/bash
echo "TANDA1_INICIO $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
( for r in atencion control base; do for tp in "posicional 0.80" "posicional 0.65" "posicional 0.50" "repetitivo 1.00"; do echo "$r $tp"; done; done ) | xargs -P 12 -L 1 bash C:/tscmp/sintetico_15-12/correr_una.sh
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 C:/tscmp/sintetico_15-12/banco_escala.py resumen > C:/tscmp/out/banco_escala_15-12/resumen_stdout.txt 2>&1
echo "TANDA1_FIN $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
