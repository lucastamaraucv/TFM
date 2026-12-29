"""Donde se diferencian las redes de la tanda (dias internos). Uso: diag_pilotos.py <pred1> <pred2> ..."""
import sys, json; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import datos_micro, numpy as np, tia1s_modelo as TM
z = np.load('C:/datos_tslif/micro_prep/filas.npz', allow_pickle=True); f = z['fm']; y, d = z['Y'][f], z['dd'][f]; n = sys.argv[1:]; P = {k: np.load(f'C:/tscmp/out/ext_micro/{k}_z.npy').astype(float) for k in n}; X = np.load('C:/datos_tslif/micro_prep/X.npy', mmap_mode='r')[f]; W = np.load('C:/datos_tslif/micro_prep/fino2.npy', mmap_mode='r'); k = z['kf'][f]
P['mezcla'] = sum(P[k_] for k_ in n)/len(n); print('AUC', {k_: round(TM.auc(y, v), 5) for k_, v in P.items()}); r = {k_: np.argsort(np.argsort(v)) for k_, v in P.items()}; print('correlacion de orden', np.corrcoef([r[k_] for k_ in n]).round(4).tolist())
ed = W[k, 13].astype(float); ab = np.abs(X[:, 4]); g = {'|obi| bajo': ab < .5, '|obi| medio': (ab >= .5) & (ab < 1.2), '|obi| alto': ab >= 1.2, 'movio hace poco': ed < np.quantile(ed, .33), 'quieto': ed > np.quantile(ed, .67)}
for c, m in g.items(): print(f'{c:16s} n {m.sum():6d}', {k_: round(TM.auc(y[m], v[m]), 4) for k_, v in P.items()})
