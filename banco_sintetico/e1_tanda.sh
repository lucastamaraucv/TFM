#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "E1_INICIO $(date +%H:%M:%S)" >> $J
( for r in gru lstm; do for s in 20269001 20269002 20269003; do for tp in "posicional 0.80" "posicional 0.65" "lejano 0.80" "repetitivo 0.80" "continuo2 0.80" "mayoria5 0.80"; do echo "$r $tp $s"; done; done; done ) | xargs -P ${NP:-8} -L 1 bash C:/tscmp/sintetico_15-12/e1.sh
rc=$?
echo "E1_FIN $(date +%H:%M:%S) codigo_xargs=$rc" >> $J
exit "$rc"
