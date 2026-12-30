"""Evaluacion de TIALIF-2H (plans/PREREG_CLOUD_TIALIF_2H_ETH.md) en ETH 2 h, bloques 0-3 de la comparativa H-M.
Brazos: TIA_ENS (media de 3 semillas), TIA_HIB (lectura con la regla de C), TIA_MIX = (TIA_ENS + E20) / 2 (COMBINACION TIA + E20, no TIA sola).
FAMILIA 1: TIA_X - E20_A0C.
FAMILIA 2 («supera a todos»): para cada brazo, prueba de interseccion-union frente a los 5 mejores de ETH en la comparativa (GBM_HistGB, ExtraTrees, MLP,
  RandomForest, CatBoost) y LOGIT_C: p_IUT = max de los p; ademas debe quedar 1.º por AUC media entre los 34 modelos y los brazos TS-LIF de ETH (descriptivo).
CRITERIO: Holm sobre los 6 p (3 de F1 + 3 p_IUT de F2). SUPERA_E20: dAUC > 0, IC95 > 0 y p_Holm6 < 0,05. SUPERA_LISTA_RIVALES (Codex r170: «supera a la lista preregistrada de rivales», no a los 34): puesto 1, dAUC > 0 e IC95 > 0
  frente a los 6 rivales, y p_Holm6 de F2 < 0,05.
Bootstrap pareado de bloques de 360 velas dentro de cada bloque (2000 replicas), como tslif_dh2_evaluar.
Uso: python tialif_2h_evaluar.py <dir_tia> <dir_rivales> [dir_tslif_dh2]"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import numpy as np
from sklearn.metrics import roc_auc_score
from tslif_puro_evaluar import AUCw, REPO, BLQ, NREP, LB

SEM, MON = 20261207, 'ETH'
RIV = ('GBM_HistGB', 'ExtraTrees', 'MLP', 'RandomForest', 'CatBoost', 'LOGIT_C')


def holm(ps):
    o = sorted((v, k) for k, v in ps.items()); out = {}
    for i, (pv, k) in enumerate(o): out[k] = min(1.0, max([out.get(x, 0) for _, x in o[:i]] + [pv * (len(o) - i)]))
    return out


def main(d, drv, ddh=None):
    z = np.load(os.path.join(REPO, 'logs_cloud', 'hm', 'mejoras', f'pred_{MON}.npz')); lc = np.load(os.path.join(REPO, 'logs_cloud', 'hd', 'logitc', f'pred_logitc_{MON}.npz'))
    rv = np.load(os.path.join(drv, f'rivales_{MON}.npz')); comp = json.load(open(os.path.join(REPO, 'logs_cloud', 'hd', 'comparativa_34_modelos_auc_por_unidad.json'), encoding='utf-8'))
    yd = z['yd'].astype(int); bl = [int(b) for b in z['bloques']]; U = []; ctrl = []
    for jb in range(4):
        t = np.load(os.path.join(d, f'tialif_{MON}_b{jb}.npz')); ev = t['ev']; assert ev[0] == bl[jb] and len(ev) == LB
        e20 = z['E20'][ev]
        P = {'TIA_ENS': t['ens'], 'TIA_HIB': t['hib'], 'TIA_MIX': (t['ens'] + e20) / 2, 'E20_A0C': e20, 'LOGIT_C': lc['LOGIT_C'][ev], 'CatBoost': z['CatBoost'][ev],
             'LightGBM': z['LightGBM'][ev], **{m: rv[m][ev] for m in ('GBM_HistGB', 'ExtraTrees', 'MLP', 'RandomForest')}}
        if 'LT' in t.files:                                                                                       # control DESCRIPTIVO (fuera de Holm): salto lineal frente al resto
            sg = lambda v: 1.0 / (1.0 + np.exp(-v)); P['TIA_SALTO_desc'] = sg(t['LS']).mean(0); P['TIA_SIN_SALTO_desc'] = sg(t['LT'] - t['LS']).mean(0)
        if ddh:
            for arq, nom in (('DH2BN', 'DH2BN'), ('V2BN', 'V2BN')):
                f = os.path.join(ddh, f'tslif_{arq}_{MON}_b{jb}.npz')
                if os.path.exists(f): x = np.load(f); assert (x['ev'] == ev).all(); P[f'{nom}_ENS'], P[f'{nom}_HIB'] = x['ens'], x['hib']
        for m, k in (('E20_A0C', 'E20_A0C'), ('LOGIT_C', 'LOGIT_C_(A1)'), ('CatBoost', 'CatBoost'), ('LightGBM', 'LightGBM'), ('GBM_HistGB', 'GBM_HistGB'), ('ExtraTrees', 'ExtraTrees'), ('MLP', 'MLP'), ('RandomForest', 'RandomForest')):
            ctrl.append(abs(roc_auc_score(yd[ev], P[m]) - comp[f'{MON}#b{jb}'][k]))
        U.append({'y': yd[ev], 'P': P, 'A': {m: AUCw(yd[ev], p) for m, p in P.items()}})
    assert max(ctrl) < 1e-9, f'rivales distintos de la comparativa: {max(ctrl)}'
    mods = [m for m in U[0]['P'] if all(m in u['P'] for u in U)]
    est = {m: float(np.mean([roc_auc_score(u['y'], u['P'][m]) for u in U])) for m in mods}; por_bloque = {m: [float(roc_auc_score(u['y'], u['P'][m])) for u in U] for m in mods}
    g = np.random.default_rng(SEM); R = {m: [] for m in mods}
    for _ in range(NREP):
        vals = {m: [] for m in mods}
        for u in U:
            st = g.integers(0, LB, -(-LB // BLQ)); ii = (st[:, None] + np.arange(BLQ)[None, :]).ravel()[:LB] % LB; w = np.bincount(ii, minlength=LB).astype(float)
            for m in mods: vals[m].append(u['A'][m](w))
        for m in mods: R[m].append(np.mean(vals[m]))
    R = {m: np.array(v) for m, v in R.items()}
    def cmp_(a, b):
        dd = R[a] - R[b]; ic = np.quantile(dd, [0.025, 0.975]).tolist()
        return {'dAUC': est[a] - est[b], 'ic95': ic, 'p_boot': float(min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))),
                'bloques_positivos': int(sum(x > y for x, y in zip(por_bloque[a], por_bloque[b])))}
    br = ('TIA_ENS', 'TIA_HIB', 'TIA_MIX')
    medias34 = {m: float(np.mean([comp[f'{MON}#b{j}'][m] for j in range(4)])) for m in comp[f'{MON}#b0'] if all(isinstance(comp[f'{MON}#b{j}'].get(m), (int, float)) for j in range(4))}
    tslif = {m: est[m] for m in mods if m.startswith(('DH2BN', 'V2BN'))}
    f1 = {a: cmp_(a, 'E20_A0C') for a in br}; f2 = {}
    for a in br:
        c = {b: cmp_(a, b) for b in RIV}; otros = {**medias34, **tslif}
        puesto = 1 + sum(v > est[a] for v in otros.values())
        f2[a] = {'frente_a': c, 'p_IUT': max(v['p_boot'] for v in c.values()), 'todos_dAUC_e_IC95_positivos': all(v['dAUC'] > 0 and v['ic95'][0] > 0 for v in c.values()),
                 'puesto_entre_34_y_brazos_TSLIF': int(puesto), 'n_comparados': len(otros) + 1}
    h = holm({**{f'F1_{a}': f1[a]['p_boot'] for a in br}, **{f'F2_{a}': f2[a]['p_IUT'] for a in br}})
    for a in br:
        f1[a] |= {'p_Holm6': h[f'F1_{a}'], 'SUPERA_E20': bool(f1[a]['dAUC'] > 0 and f1[a]['ic95'][0] > 0 and h[f'F1_{a}'] < 0.05)}
        f2[a] |= {'p_Holm6': h[f'F2_{a}'], 'SUPERA_LISTA_RIVALES': bool(f2[a]['puesto_entre_34_y_brazos_TSLIF'] == 1 and f2[a]['todos_dAUC_e_IC95_positivos'] and h[f'F2_{a}'] < 0.05)}
    sec = {a: {b: cmp_(a, b) for b in mods if b not in br and b not in RIV and b != 'E20_A0C'} for a in br}
    diag = {}
    for jb in range(4):
        m_ = json.loads(str(np.load(os.path.join(d, f'tialif_{MON}_b{jb}.npz'))['meta'])); diag[f'b{jb}'] = [{'tasas_eval': x['tasas_eval'], 'epocas': len(x['historial']), 'C_hib': x['C_hib']} for x in m_]
    res = {'moneda': MON, 'AUC_media_bloques_0_3': est, 'AUC_por_bloque': por_bloque, 'FAMILIA1_TIA_menos_E20_A0C': f1, 'FAMILIA2_supera_lista_rivales': f2,
           'criterio': 'p_Holm6 (Holm sobre 3 p de F1 y 3 p_IUT de F2); MIX es la combinacion TIA + E20', 'secundarias': sec,
           'control_rivales_iguales_a_comparativa_max_dif': float(max(ctrl)), 'diagnostico_por_bloque_y_semilla': diag, 'config': {'BLQ': BLQ, 'NREP': NREP, 'SEM': SEM}}
    json.dump(res, open(os.path.join(d, 'TIALIF_2H_evaluacion.json'), 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'diagnostico_por_bloque_y_semilla'}, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
