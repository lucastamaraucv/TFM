"""Verificacion independiente de V2: AUC y IC95 de A-S recalculados con sklearn (AUC por rangos, con pesos de remuestreo) y numpy puro, sin usar TM.auc_w.
Compara con RESULTADO_FINAL.json de paso5. Exige: AUC de ensamble igual (<1e-9) y extremos del IC95 por dias dentro de 0.0010 (error de Monte Carlo)."""
import json, numpy as np
from sklearn.metrics import roc_auc_score
OUT = 'C:/tscmp/out'; DIRP = OUT + '/prueba'; R = json.load(open(DIRP + '/RESULTADO_FINAL.json', encoding='utf-8')); SEM = R['semillas_A_S']
z = np.load(OUT + '/modelo1_test.npz'); y, dia = z['yte'], z['dia']
pa = np.mean([np.load(f'{DIRP}/A_s{s}/ptest.npy') for s in SEM], 0); ps = np.mean([np.load(f'{DIRP}/S_s{s}/ptest.npy') for s in SEM], 0)
aa, as_ = roc_auc_score(y, pa), roc_auc_score(y, ps); print('AUC A', aa, 'S', as_, 'dif', aa - as_)
assert abs(aa - R['auc_ensamble']['A']) < 1e-9 and abs(as_ - R['auc_ensamble']['S']) < 1e-9, 'AUC distinto del de paso5'
du, pos = np.unique(dia, return_inverse=True); nd = len(du); rng = np.random.default_rng(777); B = 2000; d = np.empty(B)
for i in range(B):
    w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[pos].astype(float); m = w > 0
    d[i] = roc_auc_score(y[m], pa[m], sample_weight=w[m]) - roc_auc_score(y[m], ps[m], sample_weight=w[m])
lo, hi = np.percentile(d, [2.5, 97.5]); ref = R['A_menos_S']['ic95_dias']; print('IC95 independiente', lo, hi, '| paso5', ref)
ok = abs(lo - ref[0]) < 1e-3 and abs(hi - ref[1]) < 1e-3; print('VERIFICACION_OK' if ok else 'VERIFICACION_DISCREPA')
ancho = hi - lo; se = ancho / (2 * 1.96); print('Sensibilidad: efecto minimo detectable (80 % potencia, alfa 0.05) ~', 2.8 * se)
json.dump({'auc_A': aa, 'auc_S': as_, 'ic95_independiente': [lo, hi], 'ic95_paso5': ref, 'ok': bool(ok), 'MDE_80': 2.8 * se}, open(OUT + '/V2_verificacion_independiente.json', 'w'), indent=1)
