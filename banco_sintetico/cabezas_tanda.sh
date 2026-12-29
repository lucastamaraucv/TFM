#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "CABEZAS_INICIO $(date +%H:%M:%S)" >> $J
( for s in 20269001 20269002 20269003; do for c in d40h4 d40h10; do echo "$c posicional 0.60 $s 12500"; done; done
  for t in mayoria5 tramo11; do for s in 20269001 20269002 20269003; do for c in d40h4 d40h10; do echo "$c $t 0.80 $s 4000"; done; done; done ) | xargs -P ${NP:-8} -L 1 bash C:/tscmp/sintetico_15-12/cabezas.sh
echo "CABEZAS_FIN $(date +%H:%M:%S)" >> $J
