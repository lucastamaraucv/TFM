"""Objetivos auxiliares, SOLO para entrenar: flujo firmado de operaciones y cambio del medio en [T, T + 1 s). Nunca entran como datos de entrada. aux.npy [n, 2] float16, escalado con entrenamiento interno."""
import sys, time, json, os; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D; from preparar_micro import SAL, NKF
t0 = time.time(); q = np.load(SAL + '/filas.npz', allow_pickle=True); nom, dd, kf, ft, Y, cand = (q[k] for k in ('nom', 'dd', 'kf', 'ft', 'Y', 'cand')); O = np.zeros((len(dd), 2), np.float32); lim = np.searchsorted(dd, np.arange(len(nom) + 1)); sg = lambda x, u: np.sign(x)*np.log1p(np.abs(x)/u)
for d in range(len(nom)):
    a, b = lim[d], lim[d + 1]; A = np.load(f'{D.MIC}/{nom[d]}.npy', mmap_mode='r'); f = np.r_[0., np.cumsum((np.asarray(A[:, 9]) - np.asarray(A[:, 10])).astype(np.float64))]; m = np.asarray(A[:, 0]); k = kf[a:b] - d*NKF; k1 = np.minimum(k + 10, NKF - 1); O[a:b, 0] = sg(f[k1 + 1] - f[k + 1], .01); O[a:b, 1] = sg(m[k1] - m[k], 1.)
O = np.nan_to_num(O); c = np.flatnonzero(cand); assert (np.sign(O[c, 1]) == 2*Y[c] - 1).all(), 'el signo del cambio no coincide con la etiqueta'
s = O[ft].std(0); O /= s; np.save(SAL + '/aux.npy', O.astype(np.float16)); print('FIN', round(time.time() - t0), 's; desviaciones', s, 'AUC del flujo futuro (oraculo, solo comprobacion en entrenamiento)', flush=True)
