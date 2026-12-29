#!/bin/bash
# $1=banco|curva $2=red $3=tarea $4=p $5=semilla. Una corrida de E2 (1 hilo); si falla se repite UNA vez con la misma semilla.
cd C:/tscmp/sintetico_15-12
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=C:/tscmp/out/banco_escala_15-12/jobs.log
if [ "$1" = "curva" ]; then SCRIPT=banco_escala_n.py; LOGD=C:/tscmp/out/banco_escala_15-12/curva_n; else SCRIPT=banco_escala.py; LOGD=C:/tscmp/out/banco_escala_15-12; fi
mkdir -p $LOGD
for intento in 1 2; do
  if C:/venvs/tialifms/Scripts/python.exe -B -X utf8 $SCRIPT entrenar --red $2 --tarea $3 --p $4 --semilla $5 > $LOGD/log_e2_$2_$3_p$4_s$5_i$intento.txt 2>&1 && C:/venvs/tialifms/Scripts/python.exe -B -X utf8 e2_chequea.py $1 $2 $3 $4 $5; then
    echo "OK_E2 $1 $2 $3 $4 $5 intento$intento $(date +%H:%M:%S)" >> $J; exit 0
  fi
  echo "FALLA_E2 $1 $2 $3 $4 $5 intento$intento $(date +%H:%M:%S)" >> $J
done
exit 1
