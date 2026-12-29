#!/bin/bash
echo "TANDA_K_INICIO $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
( for tp in "lejano 1.00" "lejano 0.80" "tramo11 1.00" "tramo11 0.80"; do echo "$tp"; done ) | xargs -P 4 -L 1 bash C:/tscmp/sintetico_15-12/correr_k.sh
echo "TANDA_K_FIN $(date +%H:%M:%S)" >> C:/tscmp/out/banco_escala_15-12/jobs.log
