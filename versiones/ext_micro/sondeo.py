"""Sondeo con arboles G0-G3 (protocolo §3) en dias internos: entrenar <= 19/11/2023, medir 21/11-10/12/2023."""
import sys, json, time; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D, tia1s_modelo as TM
from sklearn.ensemble import HistGradientBoostingClassifier as H
NT, NV = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); X, S, nom, cand, dd, tr, va = D.panel(); f = np.flatnonzero(cand); n = nom[dd[f]]; rng = np.random.default_rng(221222)
ft = np.sort(rng.choice(f[n <= D.FIN_INT], NT, replace=False)); fv = np.sort(rng.choice(f[(n >= D.DES0) & (n <= D.DES1)], NV, replace=False)); yt, yv = S['Y'][ft], S['Y'][fv]; print('panel', round(time.time() - t0), 's; dias de desarrollo', len(np.unique(dd[fv])), flush=True)
Rt, nn = D.matriz(S, nom, dd, ft); Rv, _ = D.matriz(S, nom, dd, fv); Lt, _ = D.matriz(S, nom, dd, ft, retraso=1); Lv, _ = D.matriz(S, nom, dd, fv, retraso=1); print('rejilla', Rt.shape, round(time.time() - t0), 's', flush=True)
g1 = [i for i, c in enumerate(nn) if c.startswith('u_') or c.endswith('_10') or c.endswith('m10') or c.endswith('s10')]; B, Bv = X[ft], X[fv]
casos = {'G0': (B, Bv), 'G1': (np.hstack([B, Rt[:, g1]]), np.hstack([Bv, Rv[:, g1]])), 'G2': (np.hstack([B, Rt]), np.hstack([Bv, Rv])), 'G3': (np.hstack([B, Lt]), np.hstack([Bv, Lv]))}; r, P = {}, {}
for c, (a, b) in casos.items():
    te = time.time(); m = H(max_iter=200, max_leaf_nodes=31, learning_rate=.08, min_samples_leaf=100, early_stopping=False, random_state=0).fit(a, yt); P[c] = m.predict_proba(b)[:, 1]; r[c] = {'auc': float(TM.auc(yv, P[c])), 'rasgos': a.shape[1], 'dias': {str(nom[d]): float(TM.auc(yv[dd[fv] == d], P[c][dd[fv] == d])) for d in np.unique(dd[fv])}}; print(c, a.shape[1], round(r[c]['auc'], 5), round(time.time() - te), 's', flush=True)
dif = lambda a, b: {'dif': r[a]['auc'] - r[b]['auc'], 'dias_a_favor': float(np.mean([r[a]['dias'][d] > r[b]['dias'][d] for d in r[a]['dias']]))}
r['contrastes'] = {f'{a}-{b}': dif(a, b) for a, b in (('G2', 'G0'), ('G2', 'G1'), ('G1', 'G0'), ('G3', 'G0'), ('G3', 'G2'))}; r['SIGUE'] = r['contrastes']['G2-G0']['dif'] >= .003 and r['contrastes']['G2-G0']['dias_a_favor'] >= .7
r['n'] = [NT, NV]; json.dump(r, open('C:/tscmp/out/ext_micro/SONDEO.json', 'w'), indent=1); np.savez('C:/tscmp/out/ext_micro/sondeo_pred.npz', fv=fv, **P); print(json.dumps({'contrastes': r['contrastes'], 'SIGUE': r['SIGUE']}, indent=1), round(time.time() - t0), 's')
