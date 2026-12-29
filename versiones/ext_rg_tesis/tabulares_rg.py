"""Modelos de tabla de la tesis (arboles de gradiente 4 y 6, ExtraTrees y regresion logistica) con los datos de RG: 21 canales del segundo actual + resumenes de la rejilla de 100 ms (0,1 a 3 s).
Entrenan con el corte normal (<= 10/12/2023). No puntuan R43, ni la prueba congelada, ni cohortes; solo se anota la AUC en las 8 192 filas de parada, como en las redes. Uso: python tabulares_rg.py [hilos] [prueba]"""
import sys, os, json, time, hashlib; H = int(sys.argv[1]) if len(sys.argv) > 1 else 12; os.environ['OMP_NUM_THREADS'] = str(H); os.environ['OPENBLAS_NUM_THREADS'] = str(H); sys.path[:0] = ['C:/tscmp/ext_micro']
import numpy as np, joblib, datos_micro as D, tia1s_modelo as TM
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, ExtraTreesClassifier as ET; from sklearn.linear_model import LogisticRegression as LR; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
P, O, NKF = 'C:/datos_tslif/micro_prep', 'C:/tscmp/out/ext_rg_tesis', 864_001; log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True); PR = len(sys.argv) > 2
q = np.load(P + '/filas_fin.npz', allow_pickle=True); nom, dd, kf, Y, ft, fp = (q[k] for k in ('nom', 'dd', 'kf', 'Y', 'ft', 'fp')); X21 = np.load(P + '/X21.npy', mmap_mode='r')
def tabla(f):
    out = None
    for d in np.unique(dd[f]):
        i = np.flatnonzero(dd[f] == d); R, nn = D.resumenes(np.load(f'{D.MIC}/{nom[d]}.npy'), (kf[f[i]] - d*NKF)//10)
        if out is None: out = np.empty((len(f), 21 + R.shape[1]), np.float32)
        out[i, :21] = X21[f[i]]; out[i, 21:] = np.nan_to_num(R)
    return out
if PR: ft = ft[dd[ft] <= 1]
assert max(nom[np.unique(dd[ft])]) <= '2023-12-10'; t0 = time.time(); A, B = tabla(ft), tabla(fp); y, yp = Y[ft].astype(int), Y[fp].astype(int); log('tabla', A.shape, B.shape, round(time.time() - t0), 's'); rng = np.random.default_rng(20261209); m1 = np.sort(rng.choice(len(ft), min(1_000_000, len(ft)), replace=False))
M = {'GBM4': (lambda: HGB(max_depth=4, max_iter=150, learning_rate=.1, random_state=20261209, early_stopping=False), None), 'GBM6': (lambda: HGB(max_depth=6, max_iter=300, learning_rate=.1, random_state=20261209, early_stopping=False), None), 'ET': (lambda: ET(n_estimators=200, min_samples_leaf=50, max_features='sqrt', n_jobs=H, random_state=20261209), m1), 'LOG': (lambda: make_pipeline(StandardScaler(), LR(C=1., max_iter=1000)), m1)}
for n, (h, s) in M.items():
    f = f'{O}/tab_{n}'
    if os.path.exists(f + '.json') and not PR: continue
    t = time.time(); m = h().fit(A if s is None else A[s], y if s is None else y[s]); a = float(TM.auc(yp, m.predict_proba(B)[:, 1])); log('FIN', n, 'AUC filas de parada', round(a, 5), round(time.time() - t), 's')
    if not PR: joblib.dump(m, f + '.joblib', compress=3); json.dump({'modelo': n, 'filas': len(ft) if s is None else len(s), 'variables': A.shape[1], 'auc_parada': a, 'min': round((time.time() - t)/60, 1), 'sha': hashlib.sha256(open(f + '.joblib', 'rb').read()).hexdigest()}, open(f + '.json', 'w'), indent=1)
log('FIN_TABULARES')
