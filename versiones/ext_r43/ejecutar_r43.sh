#!/bin/bash
# Uso: bash ejecutar_r43.sh <variante> <semilla> <hilos>. Reanuda desde checkpoint tras interrupciones externas (max 4 inicios); NaN o sello/identidad rotos paran la variante o toda la campana; nunca repite por resultado desfavorable.
V=$1; S=$2; H=${3:-7}; B=/c/tscmp/out/ext_r43; LOG=$B/jobs_r43.log; D=$B/${V}_s${S}
mkdir -p $B
[ -f "$D/FIN.json" ] && { echo "OK_YA $V $S"; exit 0; }
[ -f "$B/STOP_ALL" ] && { echo "STOP_ALL activo" ; exit 5; }
[ -f "$B/STOP_$V" ] && { echo "STOP_$V activo (variante suspendida)"; echo "OMITIDA_R43 $V $S (STOP_$V)" >> "$LOG"; exit 5; }
/c/venvs/tialifms/Scripts/python.exe -B -X utf8 /c/tscmp/ext_r43/sellar_r43.py verificar || { touch $B/STOP_ALL; echo "ABORTA_SELLO $V $S $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 4; }
N=$(grep -c "^INICIO_R43 $V $S " "$LOG" 2>/dev/null); N=${N:-0}
[ "$N" -ge 4 ] && { echo "SIN_INICIOS $V $S" >> "$LOG"; exit 1; }
I=$((N+1)); echo "INICIO_R43 $V $S inicio$I hilos$H $(date +%d/%m_%H:%M:%S)" >> "$LOG"
cd /c/tscmp/ext_r43
/c/venvs/tialifms/Scripts/python.exe -B -X utf8 entrenar_r43.py "$V" "$S" "$H" > $B/log_${V}_s${S}_i${I}.txt 2>&1; RC=$?
if [ -f "$D/FIN.json" ]; then echo "OK_R43 $V $S $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 0; fi
echo "FALLA_R43 $V $S rc=$RC $(date +%d/%m_%H:%M:%S)" >> "$LOG"
[ $RC -eq 3 ] && touch $B/STOP_$V
[ $RC -eq 4 ] && touch $B/STOP_ALL
exit 1
