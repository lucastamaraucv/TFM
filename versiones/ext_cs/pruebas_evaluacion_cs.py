"""Pruebas de la evaluacion sin tocar resultados de CS: (1) boot por matriz de dias = evaluar_r43.boot; (2) la AUC sin pesos coincide con TM.auc."""
import sys; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, evaluar_cs as V, evaluar_r43 as V43, tia1s_modelo as TM
g = np.random.default_rng(0); n = 6000; y = g.integers(0, 2, n).astype(float); dp = np.sort(g.integers(0, 28, n)); P = {k: np.round(.4*y + g.normal(size=n), r) for k, r in (('a', 6), ('b', 1), ('c', 0))}
a = V.boot(P, y, dp, 28, 2, 300, 7); b = V43.boot({k: TM.preparar_auc(v, y) for k, v in P.items()}, dp, 28, 2, 300, 7); d = max(float(np.abs(a[k] - b[k]).max()) for k in P)
U, n1, n0 = V.matriz_dias(P['b'], y, dp, 28); e = abs(U.sum()/(n1.sum()*n0.sum()) - TM.auc(y, P['b'])); print('diferencia maxima entre los dos bootstrap', d, '| AUC', e); ok = d < 1e-12 and e < 1e-12; print('RESULTADO', 'TODO OK' if ok else 'FALLA'); sys.exit(not ok)
