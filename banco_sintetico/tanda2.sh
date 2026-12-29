#!/bin/bash
echo "TANDA2_INICIO $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
( for r in atencion control base; do for tp in "repetitivo 0.80" "repetitivo 0.50" "posicional 0.55"; do echo "$r $tp"; done; done ) | xargs -P 9 -L 1 bash C:/tscmp/sintetico_15-12/correr_una.sh
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 C:/tscmp/sintetico_15-12/banco_escala.py resumen > C:/tscmp/out/banco_escala_15-12/resumen_stdout.txt 2>&1
echo "TANDA2_FIN $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
