"""A (ensamble de 5 semillas) menos ExtraTrees (ensamble de 5 semillas): descriptivo, bootstrap pareado por dias (2 000 replicas) en (a) las 100 000 filas de prueba de V2 y
(b) los estratos de V5. Entradas: out/prueba/A_s*/ptest.npy, out/modelo1_test.npz, out/et5_preds.npz, out/v5_preds.npz. Salida: out/A_vs_ET5.json (no es un contraste preregistrado)."""
import json, numpy as np
from sklearn.metrics import roc_auc_score
OUT = 'C:/tscmp/out'; SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]; B = 2000
def boot(y, pa, pb, dias, seed):
    du, pos = np.unique(dias, return_inverse=True); nd = len(du); rng = np.random.default_rng(seed); o = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[pos].astype(float); m = w > 0
        o[i] = roc_auc_score(y[m], pa[m], sample_weight=w[m]) - roc_auc_score(y[m], pb[m], sample_weight=w[m])
    return [float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))]
res = {}
z = np.load(OUT + '/modelo1_test.npz'); y, dia = z['yte'], z['dia']; et = np.load(OUT + '/et5_preds.npz')
pa = np.mean([np.load(f'{OUT}/prueba/A_s{s}/ptest.npy') for s in SEEDS], 0)
d = roc_auc_score(y, pa) - roc_auc_score(y, et['v2'])
res['V2_prueba_100000_filas_29_dias'] = {'auc_A': float(roc_auc_score(y, pa)), 'auc_ET5': float(roc_auc_score(y, et['v2'])), 'dif': float(d), 'ic95_dias': boot(y, pa, et['v2'], dia, 1)}
print(res, flush=True)
v = np.load(OUT + '/v5_preds.npz'); yv, dv = v['y'], v['dia']; pav = np.mean([v[f'A_{s}'] for s in SEEDS], 0)
for nom, f in [('V5_primario', lambda d: d >= '2024-01-16'), ('V5_secundario', lambda d: '2023-12-11' <= d <= '2024-01-14'), ('V5_interpolacion', lambda d: d <= '2023-12-09')]:
    m = np.array([f(x) for x in dv]); a, b = pav[m], et['v5'][m]
    dd = roc_auc_score(yv[m], a) - roc_auc_score(yv[m], b)
    res[nom] = {'dias': int(len(np.unique(dv[m]))), 'filas': int(m.sum()), 'auc_A': float(roc_auc_score(yv[m], a)), 'auc_ET5': float(roc_auc_score(yv[m], b)), 'dif': float(dd), 'ic95_dias': boot(yv[m], a, b, dv[m], 2)}
    print(nom, res[nom], flush=True)
json.dump(res, open(OUT + '/A_vs_ET5.json', 'w', encoding='utf-8'), indent=1); print('FIN')
