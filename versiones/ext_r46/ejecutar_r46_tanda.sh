#!/bin/bash
# Una sola tanda a la vez (lanzar solo una). Fase 0: espera a que termine la ULTIMA tanda de R43 (segmento del log posterior al ultimo TANDA_R43_INICIO) y a que no quede ningun proceso de R43.
# R46 corre solo si ese segmento tiene REPRODUCCION_ACEPTADA y ninguna averia compartida (sin STOP_ALL en R43). Verifica ademas el sello y las huellas de los archivos de entrada.
# Fase 1: hilos FIJOS = 1 corrida de 14 hilos (las cinco A originales se entrenaron con 14 hilos), independiente de la decision de hilos de R43. Fase 2: A16 con las cinco semillas, hasta 3 pasadas por lanzamiento (limite acumulado: 4 inicios por corrida).
# Fase 3: evaluacion.
B=/c/tscmp/out/ext_r46; B43=/c/tscmp/out/ext_r43; L43=$B43/jobs_r43.log; LOG=$B/jobs_r46.log; PY=/c/venvs/tialifms/Scripts/python.exe; mkdir -p $B
seg43() { awk '/^TANDA_R43_INICIO/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' $L43 2>/dev/null; }
until seg43 | grep -qE "^(TANDA_R43_EVALUADA|EVALUACION_FALLO|CAMPANA_DETENIDA|REPRODUCCION_RECHAZADA|A0_INTERRUMPIDA_SIN_FIN)" && powershell -NoProfile -ExecutionPolicy Bypass -File C:/tscmp/ext_r46/hay_r43.ps1; do sleep 120; done
if ! seg43 | grep -q "^REPRODUCCION_ACEPTADA" || [ -f $B43/STOP_ALL ]; then echo "R46_NO_CORRE $(date +%d/%m_%H:%M:%S) (R43 sin reproduccion aceptada o con STOP_ALL: aclarar antes de lanzar)" >> "$LOG"; exit 1; fi
$PY -B -X utf8 /c/tscmp/ext_r46/sellar_r46.py verificar || { touch $B/STOP_ALL; echo "ABORTA_SELLO_TANDA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 4; }
$PY -B -X utf8 /c/tscmp/ext_r46/hash_entrada_r46.py verificar || { touch $B/STOP_ALL; echo "ABORTA_ENTRADA_DISTINTA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 4; }
NP=1; H=14
echo "TANDA_R46_INICIO NP=$NP H=$H $(date +%d/%m_%H:%M:%S)" >> "$LOG"; cd /c/tscmp/ext_r46
TODAS="A16 20261022|A16 20262022|A16 20263022|A16 20264022|A16 20265022"
for pasada in 1 2 3; do
  PEND=$(echo "$TODAS" | tr '|' '\n' | while read v s; do [ -f $B/${v}_s${s}/FIN.json ] || echo "$v $s"; done)
  [ -z "$PEND" ] && break; [ -f $B/STOP_ALL ] && break
  echo "PASADA_R46 $pasada pendientes=$(echo "$PEND" | wc -l) $(date +%d/%m_%H:%M:%S)" >> "$LOG"
  echo "$PEND" | xargs -P $NP -L 1 bash -c "bash /c/tscmp/ext_r46/ejecutar_r46.sh \$0 \$1 $H"
done
echo "TANDA_R46_ENTRENAMIENTOS_FIN $(date +%d/%m_%H:%M:%S) ok=$(grep -c '^OK_R46' $LOG) falla=$(grep -c '^FALLA_R46' $LOG)" >> "$LOG"
[ -f $B/STOP_ALL ] && { echo "CAMPANA_DETENIDA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 1; }
$PY -B -X utf8 /c/tscmp/ext_r46/hash_entrada_r46.py verificar || { echo "EVALUACION_NO_CORRE_ENTRADA_DISTINTA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 1; }
if $PY -B -X utf8 evaluar_r46.py 8 > $B/evaluacion_salida.txt 2>&1 && [ -f $B/EVALUACION_R46.json ]; then echo "TANDA_R46_EVALUADA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; else echo "EVALUACION_FALLO $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 1; fi
