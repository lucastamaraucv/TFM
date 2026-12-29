cd /c/tscmp/ext_prueba58; PY="/c/venvs/tialifms/Scripts/python.exe -B -X utf8 -W ignore"
$PY prueba58.py rejilla real 4 > /c/tscmp/out/ext_prueba58/1_rejilla.log 2>&1 && $PY prueba58.py preparar real > /c/tscmp/out/ext_prueba58/2_preparar.log 2>&1 && HILOS=12 $PY prueba58.py evaluar real > /c/tscmp/out/ext_prueba58/3_evaluar.log 2>&1; echo "fin $?"
