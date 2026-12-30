#!/usr/bin/env bash
# TIALIF-2H en ETH (plans/PREREG_CLOUD_TIALIF_2H_ETH.md): espera a que termine TSLIF-DH2 (FIN_TSLIF_DH2 o FALLO en su log), regenera los rivales
# (1 proceso) y despues lanza 2 procesos de 1 hilo con los bloques {0,3} y {1,2} (Codex r170: no mas procesos concurrentes). Al final, la evaluacion preregistrada.
# Reanudable: tialif_2h.py salta los bloques cuyo .npz ya existe y los rivales no se recalculan si su .npz existe.
set -u
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8; PY=E:/venvs/tslif_cloud/Scripts/python.exe; R=E:/TS-LIF/logs_cloud; OUT=$R/tialif_2h/eth; RIV=$R/tialif_2h/rivales
mkdir -p "$OUT" "$RIV"
until grep -q "FIN_TSLIF_DH2\|FALLO" "$R/tslif_dh2_eth.log"; do sleep 120; done
echo "DH2 terminado: $(date -u)"
[ -f "$RIV/rivales_ETH.npz" ] || "$PY" tialif_2h_rivales.py "$RIV" > "$R/tialif_2h_rivales.log" 2>&1 || { echo "FALLO rivales"; exit 1; }
echo "rivales listos: $(date -u)"
"$PY" tialif_2h.py "$OUT" ETH 0,3 > "$R/tialif_2h_eth_b03.log" 2>&1 & P1=$!
"$PY" tialif_2h.py "$OUT" ETH 1,2 > "$R/tialif_2h_eth_b12.log" 2>&1 & P2=$!
wait $P1; e1=$?; wait $P2; e2=$?
[ $e1 -eq 0 ] && [ $e2 -eq 0 ] || { echo "FALLO entrenamiento $e1 $e2"; exit 1; }
echo "entrenamiento terminado: $(date -u)"
"$PY" tialif_2h_evaluar.py "$OUT" "$RIV" "$R/tslif_dh2/eth" > "$R/tialif_2h_evaluacion.log" 2>&1 || { echo "FALLO evaluacion"; exit 1; }
echo "FIN_TIALIF_2H $(date -u)"
