"""P5 (descriptiva): AUC de cada red frente a la regla OBI en las 100 000 filas de prueba de V2, con bootstrap pareado por dias (2 000 replicas). Ensambles de 5 semillas y rango por semilla (puntual).
Entradas: out/prueba/{A,S,Sp}_s*/ptest.npy, out/modelo1_test.npz (obi crudo, etiquetas, dias). Salida: out/redes_vs_OBI.json. No es un contraste preregistrado."""
import json, numpy as np
from sklearn.metrics import roc_auc_score
OUT = 'C:/tscmp/out'; SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]; B = 2000
z = np.load(OUT + '/modelo1_test.npz'); y, dia, obi = z['yte'], z['dia'], z['obi'].astype(np.float64)
du, pos = np.unique(dia, return_inverse=True); nd = len(du); rng = np.random.default_rng(31)
W = [np.bincount(rng.integers(0, nd, nd), minlength=nd)[pos].astype(float) for _ in range(B)]
res = {'auc_obi': float(roc_auc_score(y, obi))}
for b in ('A', 'S', 'Sp'):
    ps = [np.load(f'{OUT}/prueba/{b}_s{s}/ptest.npy') for s in SEEDS]; ens = np.mean(ps, 0)
    o = np.empty(B)
    for i, w in enumerate(W):
        m = w > 0; o[i] = roc_auc_score(y[m], ens[m], sample_weight=w[m]) - roc_auc_score(y[m], obi[m], sample_weight=w[m])
    por_semilla = [float(roc_auc_score(y, p) - res['auc_obi']) for p in ps]
    res[b] = {'auc_ensamble': float(roc_auc_score(y, ens)), 'dif_ensamble_menos_OBI': float(roc_auc_score(y, ens) - res['auc_obi']), 'ic95_dias': [float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))], 'dif_por_semilla': por_semilla}
    print(b, res[b], flush=True)
json.dump(res, open(OUT + '/redes_vs_OBI.json', 'w', encoding='utf-8'), indent=1); print('FIN')
