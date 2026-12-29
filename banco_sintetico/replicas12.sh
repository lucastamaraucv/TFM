#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "REPLICAS1_INICIO $(date +%H:%M:%S)" >> $J
( for r in atencion control base; do for tp in "posicional 0.65" "repetitivo 0.80"; do for s in 20269002 20269003; do echo "$r $tp $s"; done; done; done ) | xargs -P 12 -L 1 bash C:/tscmp/sintetico_15-12/correr_una_s.sh
echo "REPLICAS1_FIN $(date +%H:%M:%S)" >> $J
echo "REPLICAS2_INICIO $(date +%H:%M:%S)" >> $J
( for r in atencion control base; do for tp in "continuo2 0.80" "mayoria5 0.80"; do for s in 20269002 20269003; do echo "$r $tp $s"; done; done; done ) | xargs -P 12 -L 1 bash C:/tscmp/sintetico_15-12/correr_una_s.sh
C:/venvs/tialifms/Scripts/python.exe -B -X utf8 C:/tscmp/sintetico_15-12/banco_escala.py resumen > C:/tscmp/out/banco_escala_15-12/resumen_stdout.txt 2>&1
echo "REPLICAS2_FIN $(date +%H:%M:%S)" >> $J
