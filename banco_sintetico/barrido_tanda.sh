#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "BARRIDO_INICIO $(date +%H:%M:%S) NP=${NP:-7}" >> $J
( for s in 20269101 20269102 20269103 20269104 20269105; do for tp in "posicional 0.60" "continuo2 0.80" "tramo11 0.80"; do for c in d32h1 d32h2 d32h4 d32h8 d32h16; do echo "$c $tp $s"; done; done; done ) | xargs -P ${NP:-7} -L 1 bash C:/tscmp/sintetico_15-12/barrido.sh
rc=$?
cd C:/tscmp/sintetico_15-12
<CARPETA_DEL_AUTOR>/AppData/Local/Programs/Python/Python313/python.exe -B -X utf8 evalua_barrido.py > C:/tscmp/out/banco_escala_15-12/barrido_evaluacion.txt 2>&1
rc2=$?
echo "BARRIDO_FIN $(date +%H:%M:%S) codigo_xargs=$rc codigo_evaluador=$rc2" >> $J
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$rc2"
