"""Etapa 2: regresión logística y ExtraTrees con los mismos datos que RG en un corte temporal. Ajustes de ext_rg_tesis/tabulares_rg.py: 21 canales del segundo actual y resúmenes de la rejilla de 100 ms (0,1 a 3 s), un millón de filas de entrenamiento, semilla 20261209.
Guarda las probabilidades de las filas de evaluación sin calcular ninguna métrica. Uso: tabulares_corte.py <corte> [hilos]"""
import sys, os, json, time; H = int(sys.argv[2]) if len(sys.argv) > 2 else 12; os.environ['OMP_NUM_THREADS'] = str(H); os.environ['OPENBLAS_NUM_THREADS'] = str(H); sys.path[:0] = ['C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_micro']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
import numpy as np, joblib, datos_micro as D, sellar_tiempo as SL
from sklearn.ensemble import ExtraTreesClassifier as ET; from sklearn.linear_model import LogisticRegression as LR; from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
c = sys.argv[1]; P, O, NKF = f'C:/datos_tslif/micro_corte/{c}', 'C:/tscmp/out/ext_rg_tiempo', 864_001; log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True); mani = SL.verificar(c)
q = np.load(P + '/filas_fin.npz', allow_pickle=True); nom, dd, kf, Y, ft, fm = (q[k] for k in ('nom', 'dd', 'kf', 'Y', 'ft', 'fm')); X21 = np.load(P + '/X21.npy', mmap_mode='r'); assert max(nom[np.unique(dd[ft])]) < min(nom[np.unique(dd[fm])])
def tabla(f):
    out = None
    for d in np.unique(dd[f]):
        i = np.flatnonzero(dd[f] == d); R, _ = D.resumenes(np.load(f'{D.MIC}/{nom[d]}.npy'), (kf[f[i]] - d*NKF)//10)
        if out is None: out = np.empty((len(f), 21 + R.shape[1]), np.float32)
        out[i, :21] = X21[f[i]]; out[i, 21:] = np.nan_to_num(R)
    return out
t0 = time.time(); m = ft[np.sort(np.random.default_rng(20261209).choice(len(ft), 1_000_000, replace=False))]; A, B = tabla(m), tabla(fm); y = Y[m].astype(int); log(c, 'tablas', A.shape, B.shape, round(time.time() - t0), 's')
for n, h in (('LOG', lambda: make_pipeline(StandardScaler(), LR(C=1., max_iter=1000))), ('ET', lambda: ET(n_estimators=200, min_samples_leaf=50, max_features='sqrt', n_jobs=H, random_state=20261209))):
    f = f'{O}/tab_{c}_{n}'
    if os.path.exists(f + '.npz'): log('ya hecho', n); continue
    t = time.time(); M = h().fit(A, y); p = np.concatenate([M.predict_proba(B[i:i + 100_000])[:, 1] for i in range(0, len(B), 100_000)]).astype(np.float32); assert np.isfinite(p).all(); np.savez(f + '.tmp.npz', f=fm, p=p); os.replace(f + '.tmp.npz', f + '.npz'); json.dump({'corte': c, 'modelo': n, 'manifiesto': mani, 'filas_entrenamiento': len(m), 'variables': A.shape[1], 'sha_predicciones': SL.sha(f + '.npz'), 'min': round((time.time() - t)/60, 1)}, open(f + '.json', 'w'), indent=1); log('FIN', c, n, round(time.time() - t), 's')
