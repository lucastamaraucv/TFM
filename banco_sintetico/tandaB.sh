#!/bin/bash
echo "TANDA_B_INICIO $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
( for r in atencion control base; do for t in lejano continuo2 mayoria5 tramo11; do echo "$r $t 0.80"; done; done ) | xargs -P 12 -L 1 bash C:/tscmp/sintetico_15-12/correr_una.sh
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 C:/tscmp/sintetico_15-12/banco_escala.py resumen > C:/tscmp/out/banco_escala_15-12/resumen_stdout.txt 2>&1
echo "TANDA_B_FIN $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
