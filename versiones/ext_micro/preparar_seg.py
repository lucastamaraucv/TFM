"""Rama de 1 s ampliada: a los 10 rasgos de la tesis se suman 11 canales de libro y operaciones agregados en [T - 1 s, T) para cada segundo. Salida: X21.npy (n, 21) float32 = X.npy + 11 canales escalados con entrenamiento."""
import sys, time, json, os; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D; from preparar_micro import SAL, NKF
C11 = ('lbq', 'laq', 'ofi', 'nact', 'sv', 'vt', 'nb', 'ns', 'sube', 'baja', 'edad')
def seg(A):
    """A = rejilla del dia -> [86 401, 11] en cada segundo g (borde 10 g)."""
    k = 10*np.arange(86_401); cs = np.vstack([np.zeros(A.shape[1]), np.cumsum(np.nan_to_num(A.astype(np.float64)), 0)]); s = cs[k + 1] - cs[np.maximum(k - 9, 0)]; l = lambda x, u: np.log1p(np.maximum(x, 0)/u); sg = lambda x, u: np.sign(x)*np.log1p(np.abs(x)/u)
    return np.column_stack([l(A[k, 1], .1), l(A[k, 2], .1), sg(s[:, 4], .1), l(s[:, 5], 1.), sg(s[:, 9] - s[:, 10], .01), l(s[:, 9] + s[:, 10], .01), l(s[:, 11], 1.), l(s[:, 12], 1.), l(s[:, 6], 1.), l(s[:, 7], 1.), l(np.minimum(A[k, 13], 6e4), 1.)]).astype(np.float32)
if __name__ == '__main__':
    t0 = time.time(); q = np.load(SAL + '/filas.npz', allow_pickle=True); nom, dd, kf, ft = q['nom'], q['dd'], q['kf'], q['ft']; X = np.load(SAL + '/X.npy', mmap_mode='r'); W = np.lib.format.open_memmap(SAL + '/X21.npy.tmp', 'w+', np.float32, (len(X), 21)); W[:, :10] = X; lim = np.searchsorted(dd, np.arange(len(nom) + 1)); assert (np.diff(dd) >= 0).all()
    for d in range(len(nom)): a, b = lim[d], lim[d + 1]; W[a:b, 10:] = seg(np.load(f'{D.MIC}/{nom[d]}.npy'))[(kf[a:b] - d*NKF)//10]
    m = np.sort(np.random.default_rng(3).choice(ft, 1_000_000, replace=False)); Z = np.asarray(W[m, 10:]).astype(np.float64); mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
    for a in range(0, len(X), 1_000_000): W[a:a + 1_000_000, 10:] = np.clip(np.nan_to_num((W[a:a + 1_000_000, 10:] - mu)/sd), -6, 6)
    W.flush(); del W; os.replace(SAL + '/X21.npy.tmp', SAL + '/X21.npy'); json.dump({'canales': C11, 'media': mu.tolist(), 'desv': sd.tolist()}, open(SAL + '/x21.json', 'w')); print('FIN', round(time.time() - t0), 's')
