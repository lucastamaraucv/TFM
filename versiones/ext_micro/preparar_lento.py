"""Tercera escala: 14 canales agregados en [T - 5 s, T) para cada segundo del dia. La red mira 32 pasos de 5 s (160 s). Escalado solo con entrenamiento interno. lento.npy [dias*86 401, 14] float16."""
import sys, time, json, os; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D; from preparar_micro import SAL
NG = 86_401
def lento(A, w=50):
    k = 10*np.arange(NG); j = np.maximum(k - w, 0); B = np.nan_to_num(A.astype(np.float64)); cs = np.vstack([np.zeros(B.shape[1]), np.cumsum(B, 0)]); s = cs[k + 1] - cs[j + 1]; l = lambda x, u: np.log1p(np.maximum(x, 0)/u); sg = lambda x, u: np.sign(x)*np.log1p(np.abs(x)/u); bq, aq = B[:, 1], B[:, 2]; im = np.r_[0., np.cumsum((bq - aq)/np.maximum(bq + aq, 1e-9))]
    return np.column_stack([sg(np.nan_to_num(A[k, 0] - A[j, 0]), 1.), (im[k + 1] - im[j + 1])/w, l(bq[k], .1), l(aq[k], .1), B[k, 3], sg(s[:, 4], .1), l(s[:, 5], 1.), sg(s[:, 9] - s[:, 10], .01), l(s[:, 9] + s[:, 10], .01), l(s[:, 11], 1.), l(s[:, 12], 1.), l(s[:, 6], 1.), l(s[:, 7], 1.), l(np.minimum(B[k, 13], 6e4), 1.)]).astype(np.float32)
if __name__ == '__main__':
    t0 = time.time(); nom = np.load(SAL + '/filas.npz', allow_pickle=True)['nom']; sub = [d for d in range(0, len(nom), 6) if nom[d] <= D.FIN_INT]; Z = np.concatenate([lento(np.load(f'{D.MIC}/{nom[d]}.npy'))[300::7] for d in sub]); m, s = Z.mean(0), Z.std(0) + 1e-6; s[4] = max(s[4], .5)
    A = np.load(f'{D.MIC}/{nom[0]}.npy').copy(); a = lento(A)[5000]; A[50_000 + 1:] = 7.; assert np.array_equal(a, lento(A)[5000]), 'usa datos posteriores a T'
    W = np.lib.format.open_memmap(SAL + '/lento.npy.tmp', 'w+', np.float16, (len(nom)*NG, 14))
    for d in range(len(nom)): W[d*NG:(d + 1)*NG] = np.clip((lento(np.load(f'{D.MIC}/{nom[d]}.npy')) - m)/s, -6, 6)
    W.flush(); del W; os.replace(SAL + '/lento.npy.tmp', SAL + '/lento.npy'); json.dump({'media': m.tolist(), 'desv': s.tolist()}, open(SAL + '/lento.json', 'w')); print('FIN', round(time.time() - t0), 's')
