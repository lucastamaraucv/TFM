#!/bin/bash
# Una sola tanda a la vez (regla operativa). Fase 0: espera BARRIDO_FIN. Fase 1: A0 (reproduccion) SOLA con 14 hilos; interrupciones externas se reanudan; solo un rechazo de repro_r43.py detiene la campana.
# Fase 2: NP corridas simultaneas de H hilos con hasta 3 pasadas (las interrumpidas se reanudan desde el checkpoint). Fase 3: evaluacion. La decision de hilos (decide_hilos_r43.py) se aplica a mano y se registra.
B=/c/tscmp/out/ext_r43; LOG=$B/jobs_r43.log; mkdir -p $B; NP=${NP:-2}; H=${H:-7}
until grep -q "BARRIDO_FIN" /c/tscmp/out/banco_escala_15-12/jobs.log; do sleep 60; done
echo "TANDA_R43_INICIO NP=$NP H=$H $(date +%d/%m_%H:%M:%S)" >> "$LOG"; cd /c/tscmp/ext_r43
for i in 1 2 3 4; do [ -f $B/A0_s20261022/FIN.json ] && break; [ -f $B/STOP_ALL ] && break; bash ejecutar_r43.sh A0 20261022 14; done
[ -f $B/A0_s20261022/FIN.json ] || { echo "A0_INTERRUMPIDA_SIN_FIN $(date +%d/%m_%H:%M:%S) (no es rechazo; relanzar la tanda)" >> "$LOG"; exit 1; }
/c/venvs/tialifms/Scripts/python.exe -B -X utf8 repro_r43.py > $B/repro_resultado.txt 2>&1 || { touch $B/STOP_ALL; echo "REPRODUCCION_RECHAZADA $(date +%d/%m_%H:%M:%S) (campana detenida)" >> "$LOG"; exit 1; }
echo "REPRODUCCION_ACEPTADA $(date +%d/%m_%H:%M:%S)" >> "$LOG"
TODAS="A2 20261022|A2 20262022|A2 20263022|A2 20264022|A2 20265022|A1 20261022|A1 20262022|A1 20263022|A1 20264022|A1 20265022|A7 20261022|A7 20262022|A7 20263022|A7 20264022|A7 20265022"
for pasada in 1 2 3; do
  PEND=$(echo "$TODAS" | tr '|' '\n' | while read v s; do [ -f $B/${v}_s${s}/FIN.json ] || [ -f $B/STOP_$v ] || echo "$v $s"; done)
  [ -z "$PEND" ] && break; [ -f $B/STOP_ALL ] && break
  echo "PASADA_R43 $pasada pendientes=$(echo "$PEND" | wc -l) $(date +%d/%m_%H:%M:%S)" >> "$LOG"
  echo "$PEND" | xargs -P $NP -L 1 bash -c "bash /c/tscmp/ext_r43/ejecutar_r43.sh \$0 \$1 $H"
done
echo "TANDA_R43_ENTRENAMIENTOS_FIN $(date +%d/%m_%H:%M:%S) ok=$(grep -c '^OK_R43' $LOG) falla=$(grep -c '^FALLA_R43' $LOG)" >> "$LOG"
[ -f $B/STOP_ALL ] && { echo "CAMPANA_DETENIDA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 1; }
if /c/venvs/tialifms/Scripts/python.exe -B -X utf8 evaluar_r43.py 8 > $B/evaluacion_salida.txt 2>&1 && [ -f $B/EVALUACION_R43.json ]; then echo "TANDA_R43_EVALUADA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; else echo "EVALUACION_FALLO $(date +%d/%m_%H:%M:%S)" >> "$LOG"; exit 1; fi
