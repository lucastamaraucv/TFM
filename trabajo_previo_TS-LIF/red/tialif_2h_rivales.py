"""TIALIF-2H (plans/PREREG_CLOUD_TIALIF_2H_ETH.md): regenera las predicciones vela a vela de los 4 mejores modelos de ETH a 2 h en la comparativa de 34
(GBM_HistGB, ExtraTrees, MLP, RandomForest; CatBoost ya esta guardado en pred_ETH.npz) con el MISMO codigo, entradas (Z77), filas de entrenamiento (1 ... s - 2)
y bloques de hm_ranking_modelos, y comprueba que su AUC por bloque coincide con la comparativa (|dif| < 1e-9). No usa nada de TIA-LIF.
Uso: python tialif_2h_rivales.py <dir_salida>"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import hm_ranking_modelos as H                                                            # importa recursos antes que numpy
import numpy as np
from sklearn.metrics import roc_auc_score

MODELOS = ('GBM_HistGB', 'ExtraTrees', 'MLP', 'RandomForest')


def main(salida):
    H.recursos.limitar(); os.makedirs(salida, exist_ok=True); f = os.path.join(salida, 'rivales_ETH.npz')
    comp = json.load(open(os.path.join(H.R0, 'logs_cloud', 'hd', 'comparativa_34_modelos_auc_por_unidad.json'), encoding='utf-8'))
    for nombre, r, I62, bloques, n_esc, *_ in H.series():
        if nombre == 'ETH': break
    n = len(r); yd = np.zeros(n, int); yd[:-1] = (r[1:] > 0); Z = H.z77(r, I62, n_esc); P = {m: np.full(n, np.nan) for m in MODELOS}; ctrl = {}
    z = np.load(os.path.join(H.R0, 'logs_cloud', 'hm', 'mejoras', 'pred_ETH.npz')); assert [int(b) for b in z['bloques']] == list(bloques) and np.array_equal(z['yd'][:-1].astype(int), yd[:-1])
    for kb, s in enumerate(bloques):
        tr = np.arange(1, s - 1); ev = np.arange(s, s + H.LB)
        for m in MODELOS:
            P[m][ev] = H.MODELOS[m](Z, yd, tr, ev); a = float(roc_auc_score(yd[ev], P[m][ev])); ctrl[f'{m}#b{kb}'] = a - comp[f'ETH#b{kb}'][m]
            print(f'ETH#b{kb} {m} AUC {a:.6f} dif con la comparativa {ctrl[f"{m}#b{kb}"]:.2e}', flush=True)
        ctrl[f'CatBoost#b{kb}'] = float(roc_auc_score(yd[ev], z['CatBoost'][ev])) - comp[f'ETH#b{kb}']['CatBoost']
    mx = max(abs(v) for v in ctrl.values()); assert mx < 1e-9, f'los rivales no reproducen la comparativa: {ctrl}'
    np.savez(f, yd=yd, bloques=np.array(bloques), **P, control=json.dumps(ctrl)); print('RIVALES OK max_dif', mx, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
