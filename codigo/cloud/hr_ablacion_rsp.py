"""CLOUD H-R: ablacion de la teoria RSP en E20-A0C (pre-registro plans/PREREG_CLOUD_HR_ABLACION_RSP.md).
Uso: python hr_ablacion_rsp.py <btc_2h_dev.csv> <ind62.csv> <params.npz> <salida.json> [proyeccion=0]
"""
import json, os, sys, time, warnings
AQUI = os.path.dirname(os.path.abspath(__file__))
for _p in (AQUI, os.path.join(AQUI, '..', 'temp_scripts', 'funsearch'), os.path.join(AQUI, '..', 'temp_scripts'), os.path.join(AQUI, '..')):
    if _p not in sys.path: sys.path.insert(0, _p)
import recursos
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import rsp
from hv_volatilidad import ridge_walk_forward

T0, NB, LB = 16418, 7, 3000
REJ = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def estados_f32(r, prm, ch, p, n_fit):
    from e20_hf_sim import simular
    X, _ = simular(r, prm, float(np.std(r[1:T0])), canales=ch, in_seed=p)
    mu = X[1:n_fit].mean(0, dtype=np.float64); sd = X[1:n_fit].std(0, dtype=np.float64)      # = StandardScaler con filas T < T0-1
    X -= mu.astype(np.float32); X /= np.where(sd > 0, sd, 1.0).astype(np.float32); np.nan_to_num(X, copy=False); np.clip(X, -10, 10, out=X)
    return X


def logistica_regla_C(X, yd, bloques):
    """Protocolo PAR por bloque (filas = indice de serie i; T = i): C por log-loss en el holdout [cA+1, s-1), ajuste en [1, cA-1); final en [1, s-1)."""
    from sklearn.linear_model import LogisticRegression
    pred = np.full(len(yd), np.nan); Cs = []
    for B in bloques:
        s, cA = B['s'], B['cA']; ll = []
        for C in REJ:
            m = LogisticRegression(C=C, max_iter=3000).fit(X[1:cA - 1], yd[1:cA - 1]); q = np.clip(m.predict_proba(X[cA + 1:s - 1])[:, 1], 1e-9, 1 - 1e-9)
            yb = yd[cA + 1:s - 1]; ll.append(float(-(yb * np.log(q) + (1 - yb) * np.log(1 - q)).mean()))
        C = min(zip(ll, REJ))[1]; Cs.append(C)
        pred[s:s + LB] = LogisticRegression(C=C, max_iter=3000).fit(X[1:s - 1], yd[1:s - 1]).predict_proba(X[s:s + LB])[:, 1]
        recursos.vigilar('logistica')
    return pred, Cs


def metricas(pred, yd, R, bloques, umbral):
    from sklearn.metrics import roc_auc_score
    out = {k: [] for k in ('AUC', 'IC', 'IC_winsor', 'AUC_pond_R', 'PnL_pb')}
    for B in bloques:
        e = slice(B['s'], B['s'] + LB); p, y, Re = pred[e], yd[e], R[e]; lo, hi = np.percentile(Re, [1, 99])
        out['AUC'].append(roc_auc_score(y, p)); out['IC'].append(np.corrcoef(p, Re)[0, 1]); out['IC_winsor'].append(np.corrcoef(p, np.clip(Re, lo, hi))[0, 1])
        out['AUC_pond_R'].append(roc_auc_score(y, p, sample_weight=np.abs(Re))); out['PnL_pb'].append(float(np.mean(np.sign(p - umbral) * Re) * 1e4))
    return {k: float(np.mean(v)) for k, v in out.items()} | {'AUC_por_bloque': [float(x) for x in out['AUC']]}


def main(serie, ind, prm_f, salida, proy='0'):
    from e20e22_canales import canales
    from indicadores62 import U_p, escalar
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    recursos.limitar(); t0 = time.time(); p = int(proy)
    r = np.nan_to_num(pd.read_csv(serie).r.values.astype(np.float64)); n = len(r); I62 = pd.read_csv(ind).values.astype(np.float64); prm = dict(np.load(prm_f))
    i = np.arange(n); yd = np.zeros(n, int); yd[:-1] = (r[1:] > 0); R = np.full(n, np.nan); R[:-1] = np.expm1(r[1:])
    sg = rsp.sigma_ex_ante(r); x = r / sg; yv = np.full(n, np.nan); yv[:-1] = r[1:] / sg[:-1]
    P = rsp.ajustar(x[100:T0 - 1], yv[100:T0 - 1]); c_rsp = rsp.m(x, P)                 # parametros RSP con filas < T0
    bloques = []
    for j in range(NB):
        s = T0 + LB * j; idx = np.arange(1, s - 1); cA = int(idx[int(0.8 * len(idx))]); bloques.append({'s': s, 'cA': cA})
    ch0 = np.hstack([escalar(I62, i < T0), canales(r, [5, 22, 60])]); ch1 = np.hstack([ch0, escalar(c_rsp[:, None], i < T0)])
    val = (i >= 1) & (i <= n - 2) & np.isfinite(yv); res = {'parametros_RSP_T0': P, 'proyeccion': p, 'brazos': {}}
    for nom, ch in (('A0_PAR', ch0), ('A1_PAR+RSP', ch1)):
        X = estados_f32(r, prm, ch, p, T0 - 1); print(nom, 'estados %.0fs RAM %.0f MB' % (time.time() - t0, recursos.ram_mb()), flush=True)
        pl, Cs = logistica_regla_C(X, yd, bloques); res['brazos'][nom] = metricas(pl, yd, R, bloques, 0.5) | {'C': Cs}
        print(nom, 'logistica %.0fs' % (time.time() - t0), {k: round(v, 5) for k, v in res['brazos'][nom].items() if isinstance(v, float)}, flush=True)
        pr, inf = ridge_walk_forward(X, yv, val, bloques); del X
        nr = 'A2_PAR_ridge' if nom == 'A0_PAR' else 'A3_PAR+RSP_ridge'
        res['brazos'][nr] = metricas(pr, yd, R, bloques, 0.0) | {'lam': [inf[j]['lam'] for j in range(NB)]}
        print(nr, '%.0fs' % (time.time() - t0), {k: round(v, 5) for k, v in res['brazos'][nr].items() if isinstance(v, float)}, flush=True)
    T = np.arange(1, n - 1); Z = np.zeros((n, 77)); Z[T] = np.hstack([U_p(r, T, T0), canales(r, [5, 22, 60])[T], escalar(I62, i < T0)[T]])
    for nom, M in (('LOGIT', Z), ('LOGIT+RSP', np.hstack([Z, escalar(c_rsp[:, None], i < T0)]))):
        pr = np.full(n, np.nan)
        for B in bloques:
            sc = StandardScaler().fit(M[1:B['s'] - 1]); pr[B['s']:B['s'] + LB] = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(M[1:B['s'] - 1]), yd[1:B['s'] - 1]).predict_proba(sc.transform(M[B['s']:B['s'] + LB]))[:, 1]
        res['brazos'][nom] = metricas(pr, yd, R, bloques, 0.5)
    b = res['brazos']
    res['predicciones'] = {'P1_dAUC': b['A1_PAR+RSP']['AUC'] - b['A0_PAR']['AUC'], 'P1_dIC': b['A1_PAR+RSP']['IC'] - b['A0_PAR']['IC'],
                           'P1_cumple': bool(abs(b['A1_PAR+RSP']['AUC'] - b['A0_PAR']['AUC']) < 0.003 and b['A1_PAR+RSP']['IC'] > b['A0_PAR']['IC']),
                           'P2_cumple': bool(b['A2_PAR_ridge']['IC'] > b['A0_PAR']['IC'] and b['A2_PAR_ridge']['IC_winsor'] > b['A0_PAR']['IC_winsor'] and b['A2_PAR_ridge']['AUC'] <= b['A0_PAR']['AUC'] + 0.003),
                           'P3_cumple': bool(b['A3_PAR+RSP_ridge']['IC'] >= max(b[k]['IC'] for k in ('A0_PAR', 'A1_PAR+RSP', 'A2_PAR_ridge'))),
                           'regresion_A0_vs_N102': b['A0_PAR']['AUC'] - 0.5601928644841428}
    res['segundos'] = round(time.time() - t0); res['ram_mb'] = recursos.ram_mb()
    json.dump(res, open(salida, 'w'), indent=1, default=float)
    for k, v in b.items(): print('%-18s' % k, ' '.join('%s %.4f' % (kk, vv) for kk, vv in v.items() if isinstance(vv, float)))
    print(json.dumps(res['predicciones'], indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
