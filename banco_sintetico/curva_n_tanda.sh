#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "CURVA_N_INICIO $(date +%H:%M:%S)" >> $J
( for p in 0.60 0.55 0.52; do for s in 20269001 20269002 20269003; do echo "atencion $p $s"; done; done; echo "atencion 0.65 20269001"; echo "atencion 0.50 20269001"; for p in 0.60 0.55 0.52; do echo "control $p 20269001"; done ) | xargs -P ${NP:-6} -L 1 bash C:/tscmp/sintetico_15-12/curva_n.sh
echo "CURVA_N_FIN $(date +%H:%M:%S)" >> $J
