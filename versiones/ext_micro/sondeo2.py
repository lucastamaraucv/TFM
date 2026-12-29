"""Sondeo 2 (mismas filas y arboles que sondeo.py): anade el mercado al contado. Guarda las matrices para reutilizarlas."""
import sys, json, time, os; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D, tia1s_modelo as TM, spot_micro as SP
from sklearn.ensemble import HistGradientBoostingClassifier as H
CA = 'C:/datos_tslif/micro_prep/sondeo_mat.npz'; NT, NV = 600_000, 200_000; t0 = time.time()
if not os.path.exists(CA):
    X, S, nom, cand, dd, tr, va = D.panel(); f = np.flatnonzero(cand); n = nom[dd[f]]; rng = np.random.default_rng(221222); ft = np.sort(rng.choice(f[n <= D.FIN_INT], NT, replace=False)); fv = np.sort(rng.choice(f[(n >= D.DES0) & (n <= D.DES1)], NV, replace=False)); c, v = SP.series()
    Rt, nn = D.matriz(S, nom, dd, ft); Rv, _ = D.matriz(S, nom, dd, fv); St, ns = SP.rasgos(S, nom, dd, ft, c, v); Sv, _ = SP.rasgos(S, nom, dd, fv, c, v); np.savez(CA, ft=ft, fv=fv, Bt=X[ft], Bv=X[fv], Rt=Rt, Rv=Rv, St=St, Sv=Sv, nn=nn, ns=ns, yt=S['Y'][ft], yv=S['Y'][fv], dv=nom[dd[fv]]); print('matrices', round(time.time() - t0), 's', flush=True)
z = np.load(CA); yt, yv, dv = z['yt'], z['yv'], z['dv']; r = json.load(open('C:/tscmp/out/ext_micro/SONDEO.json')); P = np.load('C:/tscmp/out/ext_micro/sondeo_pred.npz')
for c, a, b in (('G0+contado', ('Bt', 'St'), ('Bv', 'Sv')), ('G2+contado', ('Bt', 'Rt', 'St'), ('Bv', 'Rv', 'Sv'))):
    te = time.time(); m = H(max_iter=200, max_leaf_nodes=31, learning_rate=.08, min_samples_leaf=100, early_stopping=False, random_state=0).fit(np.hstack([z[k] for k in a]), yt); p = m.predict_proba(np.hstack([z[k] for k in b]))[:, 1]; ref = c[:2]; dif = [TM.auc(yv[dv == d], p[dv == d]) - TM.auc(yv[dv == d], P[ref][dv == d]) for d in np.unique(dv)]
    r[c] = {'auc': float(TM.auc(yv, p)), 'mejora_sobre_' + ref: float(TM.auc(yv, p)) - r[ref]['auc'], 'dias_a_favor': float(np.mean(np.array(dif) > 0))}; print(c, r[c], round(time.time() - te), 's', flush=True)
json.dump(r, open('C:/tscmp/out/ext_micro/SONDEO2.json', 'w'), indent=1); print('FIN', round(time.time() - t0), 's')
