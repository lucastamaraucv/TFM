"""Analisis intermedio de FUTILIDAD (NO vinculante) de TIALIF-2H en ETH. Adenda de plans/PREREG_CLOUD_TIALIF_2H_ETH.md escrita y commiteada ANTES de que
arranque el entrenamiento en ETH (mandato del usuario 2026-10-14: «evalua epoca por epoca; si no rinde, mata el run y ejecuta otra mejor solucion»).
UNA sola mirada, cuando existen los primeros bloques de los dos procesos (b0 del proceso {0,3} y b1 del proceso {1,2}).
REGLA: PARADA_POR_FUTILIDAD si, para LOS TRES brazos de la F1 (TIA_ENS, TIA_HIB, TIA_MIX), la media de dAUC frente a E20-A0C en b0 y b1 es <= 0.
  Si algun brazo va por delante de E20 (media > 0), el run CONTINUA hasta la evaluacion preregistrada completa, sin mas miradas.
  No hay parada por exito. Parar por futilidad no infla el error de tipo I (solo puede quitar rechazos), resta potencia: con EE por bloque ~0,0046
  (EE 0,0023 de 4 bloques, V2/BTC), si la media de la mitad es 0 y el efecto real fuera el MDE (+0,008), la probabilidad condicional de pasar el primer
  escalon de Holm-6 (media final > ~0,0061) es ~10 %; con la tendencia observada (0) es ~0,01 %.
  Estas cifras son ILUSTRATIVAS (aprox. normal; Codex r177), no una garantia. Es un cribado OPERATIVO por la F1: si para, solo se informa de que se
  detuvo por el cribado de la F1; no se afirma nada de la F2 (un brazo podria recuperar terreno en b2-b3). dAUC frente al mejor rival: DESCRIPTIVO.
  Codex r177: solo cuentan artefactos de ESTE run (mtime de b0 y b1 posterior al arranque del vigia, 3.er argumento).
Uso: python tialif_2h_futilidad.py <dir_tia> <dir_rivales> <inicio_epoch_utc_del_vigia>   -> escribe <dir_tia>/FUTILIDAD.json e imprime VEREDICTO_FUTILIDAD CONTINUA | PARADA_POR_FUTILIDAD"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import recursos                                                                           # antes que numpy
import numpy as np
from sklearn.metrics import roc_auc_score

REPO, MON, LB, BLOQUES = r'E:\TS-LIF', 'ETH', 3000, (0, 1)
RIV = ('GBM_HistGB', 'ExtraTrees', 'MLP', 'RandomForest', 'CatBoost', 'LOGIT_C')


def main(d, drv, inicio):
    recursos.limitar()
    for jb in BLOQUES:
        f = os.path.join(d, f'tialif_{MON}_b{jb}.npz'); assert os.path.getmtime(f) > inicio, f'{f} es anterior al arranque del vigia: artefacto viejo'
    z = np.load(os.path.join(REPO, 'logs_cloud', 'hm', 'mejoras', f'pred_{MON}.npz')); lc = np.load(os.path.join(REPO, 'logs_cloud', 'hd', 'logitc', f'pred_logitc_{MON}.npz'))
    rv = np.load(os.path.join(drv, f'rivales_{MON}.npz')); yd = z['yd'].astype(int); bl = [int(b) for b in z['bloques']]
    por_bloque, dif = {}, {a: [] for a in ('TIA_ENS', 'TIA_HIB', 'TIA_MIX')}
    for jb in BLOQUES:
        t = np.load(os.path.join(d, f'tialif_{MON}_b{jb}.npz')); ev = t['ev']; assert ev[0] == bl[jb] and len(ev) == LB
        y, e20 = yd[ev], z['E20'][ev]
        P = {'TIA_ENS': t['ens'], 'TIA_HIB': t['hib'], 'TIA_MIX': (t['ens'] + e20) / 2, 'E20_A0C': e20, 'LOGIT_C': lc['LOGIT_C'][ev], 'CatBoost': z['CatBoost'][ev],
             **{m: rv[m][ev] for m in ('GBM_HistGB', 'ExtraTrees', 'MLP', 'RandomForest')}}
        A = {m: float(roc_auc_score(y, p)) for m, p in P.items()}; por_bloque[f'b{jb}'] = A
        for a in dif: dif[a].append(A[a] - A['E20_A0C'])
    media = {a: float(np.mean(v)) for a, v in dif.items()}
    riv_med = {m: float(np.mean([por_bloque[f'b{jb}'][m] for jb in BLOQUES])) for m in RIV}; mejor = max(riv_med, key=riv_med.get)
    desc = {a: float(np.mean([por_bloque[f'b{jb}'][a] for jb in BLOQUES])) - riv_med[mejor] for a in dif}
    futil = all(v <= 0 for v in media.values())
    res = {'hora_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), 'bloques_mirados': list(BLOQUES), 'AUC_por_bloque': por_bloque,
           'dAUC_frente_E20_por_bloque': dif, 'dAUC_frente_E20_media': media, 'inicio_vigia_epoch': inicio, 'regla': 'cribado OPERATIVO de la F1 (Codex r177): PARADA si la media de dAUC frente a E20 en b0-b1 es <= 0 para los 3 brazos',
           'descriptivo_dAUC_frente_mejor_rival': {'rival': mejor, **desc}, 'VEREDICTO': 'PARADA_POR_FUTILIDAD' if futil else 'CONTINUA'}
    json.dump(res, open(os.path.join(d, 'FUTILIDAD.json'), 'w'), indent=1)
    print(json.dumps(res)); print('VEREDICTO_FUTILIDAD', res['VEREDICTO'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
