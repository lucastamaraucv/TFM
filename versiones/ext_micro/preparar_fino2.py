"""fino2: los mismos 14 canales con cantidades en escala logaritmica desde 0,01 BTC (fino.npy usaba log1p de BTC: los volumenes pequenos quedaban aplastados y los grandes recortados). Escalado por media y desviacion de entrenamiento; recorte +-6."""
import sys, json, time, os; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D; from preparar_micro import SAL, K14, NKF
def canales2(A):
    l = lambda x, u: np.log1p(x/u); sg = lambda x, u: np.sign(x)*np.log1p(np.abs(x)/u); bq, aq, vb, vs = A[:, 1], A[:, 2], A[:, 9], A[:, 10]
    return np.column_stack([sg(np.r_[0., np.diff(A[:, 0])], 1.), (bq - aq)/(bq + aq), l(bq, .1), l(aq, .1), A[:, 3], sg(A[:, 4], .1), l(A[:, 5], 1.), sg(vb - vs, .01), l(vb + vs, .01), l(A[:, 11], 1.), l(A[:, 12], 1.), l(A[:, 6], 1.), l(A[:, 7], 1.), l(np.minimum(A[:, 13], 6e4), 1.)]).astype(np.float32)
if __name__ == '__main__':
    t0 = time.time(); nom = np.load(SAL + '/filas.npz', allow_pickle=True)['nom']; sub = [d for d in range(0, len(nom), 6) if nom[d] <= D.FIN_INT]; Z = np.concatenate([canales2(np.load(f'{D.MIC}/{nom[d]}.npy'))[1200::7] for d in sub]); Z = Z[np.isfinite(Z).all(1)]; m, s = Z.mean(0), Z.std(0) + 1e-6; s[4] = max(s[4], .5)
    print({k: [round(float(v), 2) for v in np.quantile((Z[:, i] - m[i])/s[i], [.001, .01, .5, .99, .999])] for i, k in enumerate(K14)}, flush=True); W = np.lib.format.open_memmap(SAL + '/fino2.npy.tmp', 'w+', np.float16, (len(nom)*NKF, len(K14)))
    for d in range(len(nom)): W[d*NKF:(d + 1)*NKF] = np.clip(np.nan_to_num((canales2(np.load(f'{D.MIC}/{nom[d]}.npy')) - m)/s), -6, 6)
    W.flush(); del W; os.replace(SAL + '/fino2.npy.tmp', SAL + '/fino2.npy'); json.dump({'canales': K14, 'media': m.tolist(), 'desv': s.tolist()}, open(SAL + '/fino2.json', 'w')); print('FIN', round(time.time() - t0), 's')
