#!/bin/bash
J=C:/tscmp/out/banco_escala_15-12/jobs.log
echo "E3_INICIO $(date +%H:%M:%S)" >> $J
( for r in gru lstm; do for t in contenido ultimo; do for s in 20261022 20262022 20263022; do echo "$r $t $s"; done; done; done ) | xargs -P ${NP:-6} -L 1 bash C:/tscmp/sintetico_15-12/e3.sh
rc=$?
cd C:/tscmp/sintetico_15-12
<CARPETA_DEL_AUTOR>/AppData/Local/Programs/Python/Python313/python.exe -B -X utf8 evalua_e3.py > C:/tscmp/out/banco_memoria_sintetico/e3_evaluacion.txt 2>&1
rc2=$?
echo "E3_FIN $(date +%H:%M:%S) codigo_xargs=$rc codigo_evaluador=$rc2" >> $J
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$rc2"
