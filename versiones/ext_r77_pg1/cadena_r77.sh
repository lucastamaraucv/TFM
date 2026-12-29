#!/bin/bash
# Cadena R77 (protocolo 00_protocolo_r77.md; misma logica que cadena_r64.sh, auditada en las rondas 64-68). UN solo responsable; bloqueo atomico (mkdir).
# ORDEN (decision escrita del autor del 20/12/2026: «Justo despues de R46»): R46 -> R77 (entrenamientos) -> R53/R54 (cadena sellada, se relanza SIN cambios) -> R64 (su cadena
#   sigue en espera de R53/R54 sin cambios). Desviacion de orden declarada en out/ext_r53_r54/NOTA_REORDEN_20-12.txt.
# Fase 0 (puerta): espera CADENA_FIN de la cadena sellada R47->R46. Arranca SOLO si R46 quedo EVALUADA (TANDA_R46_EVALUADA y EVALUACION_R46.json con el SHA-256 que imprimio su
#   evaluador), sin STOP_ALL en R46, sin procesos previos (espera hasta 30 min; un error de deteccion cuenta como «hay procesos») y sin listado externo del panel.
#   Si R46 termina sin evaluar, R77 NO arranca (se decide a mano).
# Fase 1: sello y huellas. Fase 2: D1 una vez (no condiciona la campana; un fallo se registra). Fase 3: 25 entrenamientos ordenados por semilla (A1R, AS, AT, SpS, AN de cada
#   semilla; hasta 3 pasadas; 14 hilos; una corrida a la vez; limite acumulado 4 inicios). Fase 4: valida las 25, relanza la cadena sellada R53/R54 y espera a que sus 5 Sp1
#   esten terminadas (relanzamiento confirmado; detecta todas sus terminaciones, bloqueos abandonados y la cadena caida). Fase 5: valida las 25 + Sp1 y evalua UNA vez
#   (marca RESERVA_ABIERTA; 2 hilos, porque R53 puede estar entrenando). STOP_ALL se comprueba antes de D1, durante la espera y antes de evaluar; un fallo COMPARTIDO de D1
#   (sello, panel, escalado o pesos) detiene la campana; un fallo propio de D1 no.
# Rutas alternativas (L47, L46, B, LOCK, PREVIOS, ESPERA_PREVIOS) SOLO con SOLO_PUERTA=1 (humo de la puerta).
D47=/c/tscmp/out/ext_r47; D46=/c/tscmp/out/ext_r46; DB=/c/tscmp/out/ext_r77_pg1; DLOCK=/c/tscmp/out/CADENA_R77.lock; DPREV=C:/tscmp/ext_r77_pg1/hay_previos_r77.ps1
if [ -z "$SOLO_PUERTA" ] && [ -n "$L47$L46$B$LOCK$PREVIOS$ESPERA_PREVIOS" ]; then echo "RUTAS ALTERNATIVAS SOLO CON SOLO_PUERTA=1"; exit 4; fi
L47=${L47:-$D47}; L46=${L46:-$D46}; B=${B:-$DB}; LOCK=${LOCK:-$DLOCK}; PREVIOS=${PREVIOS:-$DPREV}; ESPERA_PREVIOS=${ESPERA_PREVIOS:-30}
PY=/c/venvs/tialifms/Scripts/python.exe; AQ=/c/tscmp/ext_r77_pg1; D54=/c/tscmp/out/ext_r53_r54; mkdir -p $B; LOG=$B/jobs_r77.log
mkdir "$LOCK" 2>/dev/null || { echo "CADENA_R77_YA_ACTIVA o bloqueo previo $LOCK (no se lanza otra)"; exit 1; }
fin() { echo "$1 $(date +%d/%m_%H:%M:%S)" >> "$LOG"; rmdir "$LOCK"; exit ${2:-1}; }
sha_ok() { [ -f "$1" ] && [ -f "$2" ] || return 1; local esp; esp=$(grep "EVALUACION_FIN sha256" "$2" | tail -1 | awk '{print $NF}'); [ -n "$esp" ] && [ "$(sha256sum "$1" | cut -c1-64)" = "$esp" ]; }
echo "CADENA_R77_ESPERA $(date +%d/%m_%H:%M:%S)" >> "$LOG"
until grep -q "^CADENA_FIN" $L47/cadena.log 2>/dev/null; do sleep 300; done
for i in $(seq 1 $ESPERA_PREVIOS); do powershell -NoProfile -ExecutionPolicy Bypass -File $PREVIOS && break; sleep 60; done
grep -q "^TANDA_R46_EVALUADA" $L46/jobs_r46.log 2>/dev/null && sha_ok $L46/EVALUACION_R46.json $L46/evaluacion_salida.txt || fin "R77_NO_ARRANCA R46 sin evaluacion valida o JSON alterado: diagnosticar y decidir a mano"
[ -f $L46/STOP_ALL ] && fin "R77_NO_ARRANCA STOP_ALL en R46"
powershell -NoProfile -ExecutionPolicy Bypass -File $PREVIOS || fin "R77_NO_ARRANCA procesos previos activos o error al detectarlos"
[ -e /c/tscmp/logs_cloud/seg_fase0/LISTADO_GLOBAL_FASE0.json ] && fin "R77_NO_ARRANCA existe LISTADO_GLOBAL_FASE0.json"
echo "PUERTA_OK R46 evaluada $(date +%d/%m_%H:%M:%S)" >> "$LOG"
[ -n "$SOLO_PUERTA" ] && { rmdir "$LOCK"; exit 0; }
powershell -NoProfile -ExecutionPolicy Bypass -File $AQ/hay_activos_r77.ps1 || fin "CADENA_ABORTA hay procesos R77 activos o error al detectarlos"
$PY -B -X utf8 $AQ/sellar_r77.py verificar || { touch $B/STOP_ALL; fin "ABORTA_SELLO_TANDA" 4; }
$PY -B -X utf8 $AQ/hash_entrada_r77.py verificar || { touch $B/STOP_ALL; fin "ABORTA_ENTRADA_DISTINTA" 4; }
[ -f $B/STOP_ALL ] && fin "CAMPANA_DETENIDA (STOP_ALL antes de D1)"
cd $AQ
if [ -f $B/D1_R77.json ]; then echo "D1_YA_HECHO" >> "$LOG"
elif $PY -B -X utf8 $AQ/d1_r77.py 8 > $B/d1_salida.txt 2>&1 && [ -f $B/D1_R77.json ]; then echo "D1_HECHO $(date +%d/%m_%H:%M:%S)" >> "$LOG"
elif grep -qE "SELLO ROTO|ABORTA_PANEL|ESCALADO DISTINTO|PESOS DISTINTOS" $B/d1_salida.txt; then touch $B/STOP_ALL; fin "ABORTA_D1_FALLO_COMPARTIDO (sello, panel, escalado o pesos): se detiene la campana" 4
else echo "D1_FALLO propio del diagnostico (no condiciona la campana; ver d1_salida.txt) $(date +%d/%m_%H:%M:%S)" >> "$LOG"; fi
NP=1; H=14
echo "TANDA_R77_INICIO NP=$NP H=$H $(date +%d/%m_%H:%M:%S)" >> "$LOG"
TODAS=$(for s in 20261022 20262022 20263022 20264022 20265022; do for v in A1R AS AT SpS AN; do printf '%s %s|' $v $s; done; done); TODAS=${TODAS%|}
for pasada in 1 2 3; do
  PEND=$(echo "$TODAS" | tr '|' '\n' | while read v s; do [ -f $B/${v}_s${s}/FIN.json ] || echo "$v $s"; done)
  [ -z "$PEND" ] && break; [ -f $B/STOP_ALL ] && break
  echo "PASADA_R77 $pasada pendientes=$(echo "$PEND" | wc -l) $(date +%d/%m_%H:%M:%S)" >> "$LOG"
  echo "$PEND" | xargs -P $NP -L 1 bash -c "bash $AQ/ejecutar_r77.sh \$0 \$1 $H"
done
[ -f $B/STOP_ALL ] && fin "CAMPANA_DETENIDA (STOP_ALL durante R77)"
N=$(echo "$TODAS" | tr '|' '\n' | while read v s; do [ -f $B/${v}_s${s}/FIN.json ] && echo x; done | wc -l)
[ "$N" -eq 25 ] || fin "R77_INCOMPLETA $N/25: no se evalua; decidir a mano"
echo "TANDA_R77_ENTRENAMIENTOS_FIN 25/25 $(date +%d/%m_%H:%M:%S) ok=$(grep -c '^OK_R77' $LOG) falla=$(grep -c '^FALLA_R77' $LOG)" >> "$LOG"
# Fase 4: relanzar la cadena sellada R53/R54 (sin cambios), CONFIRMAR el relanzamiento y esperar sus 5 Sp1
L54LOCK=/c/tscmp/out/CADENA_R53_R54.lock; HAYC="powershell -NoProfile -ExecutionPolicy Bypass -File $AQ/hay_cadena_r53_r54_r77.ps1"
seg54() { awk '/^CADENA_R53_R54_ESPERA/{buf=""; v=1} v{buf=buf $0 "\n"} END{printf "%s", buf}' $D54/jobs_r53_r54.log 2>/dev/null; }
nsp1() { for s in 20261022 20262022 20263022 20264022 20265022; do [ -f $D54/Sp1_s${s}/FIN.json ] && echo x; done | wc -l; }
[ -f $B/EVALUACION_R77.json ] || [ -f $B/RESERVA_ABIERTA ] && fin "EVALUACION_YA_EXISTE o RESERVA_ABIERTA antes de relanzar R53/R54: no se relanza ni se evalua"
FIN54="^(CADENA_R53_R54_FIN|R53_R54_NO_ARRANCA|CADENA_ABORTA|CAMPANA_DETENIDA|R54_INCOMPLETA|R54_INVALIDA|R53_INCOMPLETA|CORRIDAS_INVALIDAS|EVALUACION_FALLO|EVALUACION_YA_EXISTE|EVALUACION_NO_CORRE|ABORTA_SELLO_TANDA|ABORTA_ENTRADA_DISTINTA)"
if [ "$(nsp1)" -eq 5 ]; then echo "SP1_YA_COMPLETAS (reanudacion: no se relanza R53/R54) $(date +%d/%m_%H:%M:%S)" >> "$LOG"
elif [ -d $L54LOCK ]; then
  $HAYC && echo "R53_R54_YA_ACTIVA (no se relanza) $(date +%d/%m_%H:%M:%S)" >> "$LOG" || fin "R77_BLOQUEO_R53_R54_ABANDONADO (bloqueo sin proceso o deteccion fallida): decidir a mano"
else
  NANT=$(grep -c "^CADENA_R53_R54_ESPERA" $D54/jobs_r53_r54.log 2>/dev/null); NANT=${NANT:-0}
  (cd /c/tscmp/ext_r53_r54 && nohup bash /c/tscmp/ext_r53_r54/cadena_r53_r54.sh >> $D54/cadena_stdout.txt 2>&1 &)
  OK=0; for i in $(seq 1 24); do sleep 5; N54=$(grep -c "^CADENA_R53_R54_ESPERA" $D54/jobs_r53_r54.log 2>/dev/null); [ "${N54:-0}" -gt "$NANT" ] && [ -d $L54LOCK ] && { OK=1; break; }; done
  [ $OK -eq 1 ] || fin "R77_RELANZAMIENTO_R53_R54_FALLO (no aparecio una nueva CADENA_R53_R54_ESPERA con bloqueo en 120 s): decidir a mano"
  echo "R53_R54_RELANZADA (nueva espera y bloqueo confirmados) $(date +%d/%m_%H:%M:%S)" >> "$LOG"
fi
until [ "$(nsp1)" -eq 5 ]; do
  [ -f $B/STOP_ALL ] && fin "CAMPANA_DETENIDA (STOP_ALL durante la espera de las Sp1)"
  seg54 | grep -qE "$FIN54" && [ "$(nsp1)" -lt 5 ] && fin "R77_SIN_SP1 la cadena R53/R54 termino sin las 5 Sp1: no se evalua; decidir a mano"
  if ! $HAYC; then sleep 60; [ "$(nsp1)" -eq 5 ] || fin "R77_SIN_SP1 la cadena R53/R54 ya no esta activa (o fallo la deteccion) y faltan Sp1: decidir a mano"; fi
  sleep 600
done
echo "SP1_COMPLETAS 5/5 $(date +%d/%m_%H:%M:%S)" >> "$LOG"
[ -f $B/STOP_ALL ] && fin "CAMPANA_DETENIDA (STOP_ALL antes de evaluar)"
$PY -B -X utf8 $AQ/evaluar_r77.py validar >> "$LOG" 2>&1 || fin "CORRIDAS_INVALIDAS (validar_fin de las 25 + Sp1): no se evalua; decidir a mano"
[ -f $B/EVALUACION_R77.json ] || [ -f $B/RESERVA_ABIERTA ] && fin "EVALUACION_YA_EXISTE o RESERVA_ABIERTA: la reserva no se vuelve a abrir"
$PY -B -X utf8 $AQ/sellar_r77.py verificar || fin "EVALUACION_NO_CORRE_SELLO_ROTO"
$PY -B -X utf8 $AQ/hash_entrada_r77.py verificar || fin "EVALUACION_NO_CORRE_ENTRADA_DISTINTA"
[ -f $B/STOP_ALL ] && fin "CAMPANA_DETENIDA (STOP_ALL justo antes de evaluar)"
if $PY -B -X utf8 $AQ/evaluar_r77.py 2 > $B/evaluacion_salida.txt 2>&1 && [ -f $B/EVALUACION_R77.json ]; then echo "TANDA_R77_EVALUADA $(date +%d/%m_%H:%M:%S)" >> "$LOG"; else fin "EVALUACION_FALLO"; fi
fin "CADENA_R77_FIN" 0
