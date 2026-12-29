#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "E2_INICIO $(date +%H:%M:%S)" >> $J
( for p in 0.60 0.55 0.52; do for s in 20269002 20269003; do echo "curva control posicional $p $s"; done; done
  for s in 20269001 20269002 20269003; do echo "banco atencion posicional 1.00 $s"; done
  for tp in "posicional 0.50" "lejano 1.00" "repetitivo 1.00" "repetitivo 0.50" "continuo2 1.00" "mayoria5 1.00" "tramo11 1.00"; do for s in 20269002 20269003; do echo "banco atencion $tp $s"; done; done ) | xargs -P ${NP:-8} -L 1 bash C:/tscmp/sintetico_15-12/e2.sh
rc=$?
cd C:/tscmp/sintetico_15-12
<CARPETA_DEL_AUTOR>/AppData/Local/Programs/Python/Python313/python.exe -B -X utf8 evalua_e2.py > C:/tscmp/out/banco_escala_15-12/e2_evaluacion.txt 2>&1
rc2=$?
echo "E2_FIN $(date +%H:%M:%S) codigo_xargs=$rc codigo_evaluador=$rc2" >> $J
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$rc2"
