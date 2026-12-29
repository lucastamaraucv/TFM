#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "TANDA_O2_INICIO $(date +%H:%M:%S)" >> $J
( for r in lstm gru; do for tp in "posicional 1.00" "posicional 0.80" "posicional 0.65" "posicional 0.55" "posicional 0.50" "repetitivo 1.00" "repetitivo 0.80" "repetitivo 0.50" "lejano 1.00" "lejano 0.80" "continuo2 1.00" "continuo2 0.80" "mayoria5 1.00" "mayoria5 0.80" "tramo11 1.00" "tramo11 0.80" "paridad2 1.00"; do for s in 20269001 20269002 20269003; do echo "$r $tp $s"; done; done; done ) | xargs -P 10 -L 1 bash C:/tscmp/sintetico_15-12/correr_o2.sh
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 C:/tscmp/sintetico_15-12/banco_escala_o2.py resumen > C:/tscmp/out/banco_escala_15-12/o2_resumen_stdout.txt 2>&1
echo "TANDA_O2_FIN $(date +%H:%M:%S)" >> $J
