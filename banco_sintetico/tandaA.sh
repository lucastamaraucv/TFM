#!/bin/bash
echo "TANDA_A_INICIO $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
( for r in atencion control base; do for t in lejano mayoria5 paridad2 tramo11 continuo2; do echo "$r $t 1.00"; done; done ) | xargs -P 15 -L 1 bash C:/tscmp/sintetico_15-12/correr_una.sh
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 C:/tscmp/sintetico_15-12/banco_escala.py resumen > C:/tscmp/out/banco_escala_15-12/resumen_stdout.txt 2>&1
echo "TANDA_A_FIN $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
