"""Prepara en disco (memmap compartido) lo que usan todos los entrenamientos de la campana micro. Dias internos: entrenar <= 19/11, desarrollo 21/11-10/12. No escribe nada de la prueba congelada.
Escalado y cuantiles SOLO con filas de entrenamiento <= 19/11/2023."""
import sys, json, time; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, datos_micro as D, tia1s_modelo as TM
SAL = 'C:/datos_tslif/micro_prep'; K14 = ('dm', 'obi', 'lbq', 'laq', 'spr', 'ofi', 'nact', 'sv', 'vt', 'nb', 'ns', 'sube', 'baja', 'edad'); NKF = 864_001


def canales(A):
    """Rejilla del dia -> 14 canales por tramo de 100 ms, transformados (sin escalar)."""
    sg = lambda x: np.sign(x)*np.log1p(np.abs(x)); bq, aq, vb, vs = A[:, 1], A[:, 2], A[:, 9], A[:, 10]
    return np.column_stack([sg(np.r_[0., np.diff(A[:, 0])]), (bq - aq)/(bq + aq), np.log1p(bq), np.log1p(aq), A[:, 3], sg(A[:, 4]), np.log1p(A[:, 5]), sg(vb - vs), np.log1p(vb + vs), np.log1p(A[:, 11]), np.log1p(A[:, 12]), np.log1p(A[:, 6]), np.log1p(A[:, 7]), np.log1p(np.minimum(A[:, 13], 6e4))]).astype(np.float32)


if __name__ == '__main__':
    import os; os.makedirs(SAL, exist_ok=True); t0 = time.time(); X, S, nom, cand, dd, tr, va = D.panel(); f = np.flatnonzero(cand); n = nom[dd[f]]; rng = np.random.default_rng(231222)
    ft = f[n <= D.FIN_INT]; fdes = rng.permutation(f[(n >= D.DES0) & (n <= D.DES1)]); fp, fm = np.sort(fdes[:30_000]), np.sort(fdes[30_000:230_000]); mu, sd = TM.ajustar_escalado(X, ft, np.random.default_rng(1)); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True); np.save(SAL + '/X.npy', X)
    q9 = np.quantile(X[np.sort(rng.choice(ft, 1_000_000, replace=False))].astype(np.float64), np.linspace(.01, .99, 9), axis=0).T.astype(np.float32); kf = dd.astype(np.int64)*NKF + 10*D.g_de(S, np.arange(len(dd)))
    np.savez(SAL + '/filas.npz', ft=ft, fp=fp, fm=fm, Y=S['Y'], dd=dd, kf=kf, nom=nom, mu=mu, sd=sd, q9=q9, cand=cand); print('panel', len(ft), len(fdes), round(time.time() - t0), 's', flush=True)
    sub = [d for d in range(0, len(nom), 6) if nom[d] <= D.FIN_INT]; Z = np.concatenate([canales(np.load(f'{D.MIC}/{nom[d]}.npy'))[1200::7] for d in sub]); Z = Z[np.isfinite(Z).all(1)]; m, s = Z.mean(0), Z.std(0) + 1e-6
    W = np.lib.format.open_memmap(SAL + '/fino.npy.tmp', 'w+', np.float16, (len(nom)*NKF, len(K14)))
    for d in range(len(nom)): W[d*NKF:(d + 1)*NKF] = np.clip(np.nan_to_num((canales(np.load(f'{D.MIC}/{nom[d]}.npy')) - m)/s), -6, 6)
    W.flush(); del W; os.replace(SAL + '/fino.npy.tmp', SAL + '/fino.npy'); json.dump({'canales': K14, 'media': m.tolist(), 'desv': s.tolist()}, open(SAL + '/fino.json', 'w')); print('FIN_PREPARAR', round(time.time() - t0), 's', flush=True)
