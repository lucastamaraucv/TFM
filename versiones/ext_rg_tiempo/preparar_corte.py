"""Prepara los datos de RG para un corte temporal anterior. Todo lo que se ajusta (escalados, cuantiles) sale SOLO de los días de entrenamiento de ese corte.
Mismas funciones que ext_micro (preparar_micro, preparar_fino2, preparar_seg, cuantiles_f); solo cambian las fechas. El cargador se limita al último día de evaluación. Se evalúan todas las filas elegibles.
Uso: preparar_corte.py <corte>   (fechas en CORTES)"""
import sys, json, time, os; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import numpy as np, datos_micro as D, tia1s_modelo as TM
from preparar_micro import K14, NKF
from preparar_fino2 import canales2
from preparar_seg import seg
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
CORTES = {'c1': ('2023-07-31', '2023-08-02', '2023-08-29'), 'c2': ('2023-08-31', '2023-09-02', '2023-09-29'), 'c3': ('2023-09-30', '2023-10-02', '2023-10-29')}


def escala_fino(nom, fin):
    sub = [d for d in range(0, len(nom), 6) if nom[d] <= fin]; Z = np.concatenate([canales2(np.load(f'{D.MIC}/{nom[d]}.npy'))[1200::7] for d in sub]); Z = Z[np.isfinite(Z).all(1)]; m, s = Z.mean(0), Z.std(0) + 1e-6; s[4] = max(s[4], .5); return m, s


def fino_dia(n, m, s): return np.clip(np.nan_to_num((canales2(np.load(f'{D.MIC}/{n}.npy')) - m)/s), -6, 6).astype(np.float16)


if __name__ == '__main__':
    c = sys.argv[1]; fin, e0, e1 = CORTES[c]; import entrenar_r77 as E; E.HASTA = e1; assert fin < e0 <= e1 <= '2023-11-19'; t0 = time.time(); SAL = f'C:/datos_tslif/micro_corte/{c}'; os.makedirs(SAL, exist_ok=True); lg = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    if os.path.exists(SAL + '/LISTO.json'): lg('ya listo'); sys.exit(0)
    X, S, nom, cand, dd, *_ = D.panel(); nom = np.asarray(nom); nd, N, Y = len(nom), len(dd), S['Y']; assert (np.sort(nom) == nom).all() and (np.diff(dd) >= 0).all() and nom[-1] == e1 and len(X) == N; kf = dd.astype(np.int64)*NKF + 10*D.g_de(S, np.arange(N))
    f = np.flatnonzero(cand); n = nom[dd[f]]; ft, fe = f[n <= fin], f[(n >= e0) & (n <= e1)]; fm = fe.copy(); fp = np.sort(np.random.default_rng(20261223).choice(ft, 8192, replace=False)); assert len(np.unique(fm)) == len(fm) and len(np.unique(dd[fm])) == 28; lg(c, 'entrenar', len(ft), 'filas', len(np.unique(dd[ft])), 'días; evaluar', len(fm), 'filas', len(np.unique(dd[fm])), 'días; último día cargado', nom[-1])
    mu, sd = TM.ajustar_escalado(X, ft, np.random.default_rng(1)); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True); q9 = np.quantile(X[np.sort(np.random.default_rng(20261224).choice(ft, min(1_000_000, len(ft)), replace=False))].astype(np.float64), np.linspace(.01, .99, 9), axis=0).T.astype(np.float32); np.savez(SAL + '/filas_fin.npz', Y=Y, dd=dd, kf=kf, nom=nom, q9=q9, ft=ft, fp=fp, fm=fm, mu=mu, sd=sd); lg('filas')
    lim = np.searchsorted(dd, np.arange(nd + 1)); W = np.lib.format.open_memmap(SAL + '/X21.npy.tmp', 'w+', np.float32, (N, 21)); W[:, :10] = X; del X
    for d in range(nd): a, b = lim[d], lim[d + 1]; W[a:b, 10:] = seg(np.load(f'{D.MIC}/{nom[d]}.npy'))[(kf[a:b] - d*NKF)//10]
    m = np.sort(np.random.default_rng(3).choice(ft, min(1_000_000, len(ft)), replace=False)); Z = np.asarray(W[m, 10:]).astype(np.float64); m1, s1 = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
    for a in range(0, N, 1_000_000): W[a:a + 1_000_000, 10:] = np.clip(np.nan_to_num((W[a:a + 1_000_000, 10:] - m1)/s1), -6, 6)
    W.flush(); del W; os.replace(SAL + '/X21.npy.tmp', SAL + '/X21.npy'); lg('X21')
    m2, s2 = escala_fino(nom, fin); W = np.lib.format.open_memmap(SAL + '/fino2.npy.tmp', 'w+', np.float16, (nd*NKF, len(K14)))
    for d in range(nd): W[d*NKF:(d + 1)*NKF] = fino_dia(nom[d], m2, s2)
    W.flush(); del W; os.replace(SAL + '/fino2.npy.tmp', SAL + '/fino2.npy'); lg('fino2')
    import torch, red_micro as RM; w = np.load(SAL + '/fino2.npy', mmap_mode='r'); g = np.sort(np.random.default_rng(5).choice(ft, 200_000, replace=False)); red = RM.MR2(q9, np.tile(np.arange(5.)[None], (56, 1))); b = np.arange(-31, 1)[None]; Q = np.concatenate([red.senales(torch.from_numpy(w[kf[g[a:a + 5000]][:, None] + b].astype(np.float32))).numpy() for a in range(0, len(g), 5000)]); q = np.quantile(Q.astype(np.float64), [.01, .25, .5, .75, .99], axis=0).T.astype(np.float32)
    for i in range(len(q)):
        if (np.diff(q[i]) < 1e-2).any(): q[i] = np.linspace(q[i, 0], max(q[i, -1], q[i, 0] + .1), 5)
    np.save(SAL + '/qf.npy', q); json.dump({'corte': c, 'fin_entrenamiento': fin, 'evaluacion': [e0, e1], 'dias_entrenamiento': len(np.unique(dd[ft])), 'dias_evaluacion': len(np.unique(dd[fm])), 'filas_entrenamiento': len(ft), 'filas_evaluacion': len(fm), 'ultimo_dia_cargado': str(nom[-1]), 'min': round((time.time() - t0)/60, 1)}, open(SAL + '/LISTO.json', 'w'), indent=1); lg('LISTO', c)
