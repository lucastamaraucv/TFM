#!/bin/bash
# Tanda 1, su evaluación, tanda 2 y su evaluación. Cada paso solo empieza si el anterior acabó bien.
cd /c/tscmp/ext_pista; PY="/c/venvs/tialifms/Scripts/python.exe -B -X utf8 -W ignore"
for t in 1 2; do
  $PY lanzar_pista.py $t || { echo "parada en la tanda $t"; exit 1; }
  [ -e /c/tscmp/out/ext_pista/EVALUACION_$t.json ] || HILOS=10 $PY evaluar_pista.py real $t || { echo "fallo al evaluar la tanda $t"; exit 1; }
done
echo CADENA_TERMINADA
