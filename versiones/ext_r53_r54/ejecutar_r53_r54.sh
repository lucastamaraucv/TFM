#!/bin/bash
# Uso: bash ejecutar_r53_r54.sh <variante S1|Sp1|AU> <semilla> <hilos>. Reanuda desde checkpoint SOLO tras interrupciones externas (el proceso desaparece sin traza de error de Python); limite ACUMULADO de 4 inicios por corrida entre lanzamientos.
# Un error de Python (Traceback), NaN, sello roto o identidad rota detiene toda la campana (STOP_ALL): nunca se repite por un error tecnico no identificado ni por un resultado desfavorable.
V=$1; S=$2; H=${3:-14}; B=/c/tscmp/out/ext_r53_r54; LOG=$B/jobs_r53_r54.log; D=$B/${V}_s${S}
mkdir -p $B
[ "$H" = "14" ] || { echo "HILOS_DISTINTOS_DE_14 $V $S $H" >> "$LOG"; exit 4; }
[ -f "$D/FIN.json" ] && { echo "OK_YA $V $S"; exit 0; }
[ -f "$B/STOP_ALL" ] && { echo "STOP_ALL activo" ; exit 5; }
/c/venvs/tialifms/Scripts/python.exe -B -X utf8 /c/tscmp/ext_r53_r54/sellar_r53_r54.py verificar || { touch $B/STOP_ALL; echo "ABORTA_SELLO $V $S $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 4; }
N=$(grep -c "^INICIO_R53_R54 $V $S " "$LOG" 2>/dev/null); N=${N:-0}
[ "$N" -ge 4 ] && { echo "SIN_INICIOS $V $S" >> "$LOG"; exit 1; }
I=$((N+1)); echo "INICIO_R53_R54 $V $S inicio$I hilos$H $(date +%d/%m_%H:%M:%S)" >> "$LOG"
cd /c/tscmp/ext_r53_r54
/c/venvs/tialifms/Scripts/python.exe -B -X utf8 entrenar_r53_r54.py "$V" "$S" "$H" > $B/log_${V}_s${S}_i${I}.txt 2>&1; RC=$?
if [ -f "$D/FIN.json" ]; then echo "OK_R53_R54 $V $S $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 0; fi
echo "FALLA_R53_R54 $V $S rc=$RC $(date +%d/%m_%H:%M:%S)" >> "$LOG"
[ $RC -eq 3 ] && touch $B/STOP_ALL
[ $RC -eq 4 ] && touch $B/STOP_ALL
grep -q "Traceback" $B/log_${V}_s${S}_i${I}.txt && { touch $B/STOP_ALL; echo "ERROR_TECNICO_STOP_ALL $V $S (Traceback en el log)" >> "$LOG"; }
exit 1
