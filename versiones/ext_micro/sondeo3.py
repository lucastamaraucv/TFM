"""Sondeo 3: ¿aportan los flujos nuevos de 10, 30 y 60 s (100, 300 y 600 tramos)? Mismas filas y arboles."""
import sys, json, time; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D, tia1s_modelo as TM
from sklearn.ensemble import HistGradientBoostingClassifier as H
t0 = time.time(); z = np.load('C:/datos_tslif/micro_prep/sondeo_mat.npz'); q = np.load('C:/datos_tslif/micro_prep/filas.npz', allow_pickle=True); X = None
kf, dd, nom = q['kf'], q['dd'], q['nom']; NKF = 864_001
def mat(f):
    out = None
    for d in np.unique(dd[f]):
        i = np.flatnonzero(dd[f] == d); R, nn = D.resumenes(np.load(f'{D.MIC}/{nom[d]}.npy'), (kf[f[i]] - d*NKF)//10, ventanas=(100, 300, 600)); out = np.empty((len(f), R.shape[1]), np.float32) if out is None else out; out[i] = R
    return out[:, 5:], nn[5:]
Lt, nn = mat(z['ft']); Lv, _ = mat(z['fv']); print('rejilla', Lt.shape, round(time.time() - t0), 's', flush=True); yt, yv, dv = z['yt'], z['yv'], z['dv']; P = np.load('C:/tscmp/out/ext_micro/sondeo_pred.npz')['G2']
m = H(max_iter=200, max_leaf_nodes=31, learning_rate=.08, min_samples_leaf=100, early_stopping=False, random_state=0).fit(np.hstack([z['Bt'], z['Rt'], Lt]), yt); p = m.predict_proba(np.hstack([z['Bv'], z['Rv'], Lv]))[:, 1]
r = {'auc': float(TM.auc(yv, p)), 'mejora_sobre_G2': float(TM.auc(yv, p) - TM.auc(yv, P)), 'dias_a_favor': float(np.mean([TM.auc(yv[dv == d], p[dv == d]) > TM.auc(yv[dv == d], P[dv == d]) for d in np.unique(dv)]))}; json.dump(r, open('C:/tscmp/out/ext_micro/SONDEO3.json', 'w')); print(r, round(time.time() - t0), 's')
