"""Causalidad de punta a punta: se corrompe la rejilla de un dia desde el tramo posterior a T y se recalculan las entradas; no deben cambiar. Tambien: cambiar un paso no altera las salidas anteriores de la capa recurrente. Y kf[f] es el borde T exacto."""
import sys; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import numpy as np, torch, entrenar_micro as T, datos_micro as DM, preparar_seg as SG, preparar_fino2 as F2, preparar_lento as PL, recurrente as RE
D = T.Datos(); q = np.random.default_rng(5)
for d in (10, 120, 200):
    A = np.load(f'{DM.MIC}/{D.nom[d]}.npy').copy(); g = 40_000 + int(q.integers(1000)); k = 10*g; a, b, c = SG.seg(A)[g], F2.canales2(A[:k + 1])[-32:], PL.lento(A)[g]; A2 = A.copy(); A2[k + 1:] = 1e3; assert np.array_equal(a, SG.seg(A2)[g]) and np.array_equal(b, F2.canales2(A2)[k - 31:k + 1]) and np.array_equal(c, PL.lento(A2)[g])
P, S, nom, cand, dd, tr, va = DM.panel(); f = q.choice(D.ft, 5000, replace=False); g = DM.g_de(S, f); assert np.array_equal(D.kf[f], dd[f].astype(np.int64)*864_001 + 10*g); f = f[np.argsort(dd[f])][::50]; e = 0
for i in f:                                                                              # la etiqueta mira [T, T + 1 s): el signo del medio despues de T es la etiqueta, y el estado en kf es el del borde T
    A = np.load(f'{DM.MIC}/{nom[dd[i]]}.npy', mmap_mode='r'); k = int(D.kf[i] - int(dd[i])*864_001); e += (np.sign(A[k + 10, 0] - A[k, 0]) == 2*D.Y[i] - 1)
print('etiqueta = signo del medio entre T y T + 1 s:', e, 'de', len(f)); assert e == len(f)
torch.manual_seed(0); N = 8; I, G = torch.randn(4, 32, N), torch.randn(4, 32, N); U, Ug = torch.randn(N, 2*N)*.1, torch.randn(N, 2*N)*.1; p = (U, Ug, torch.zeros(N), torch.full((N,), .14), torch.full((N,), .26)); o = RE.rtslif(I, G, *p); I2, G2 = I.clone(), G.clone(); I2[:, 20:] = 9.; G2[:, 20:] = 9.; o2 = RE.rtslif(I2, G2, *p); assert all(torch.equal(u[:, :20], v[:, :20]) for u, v in zip(o, o2)); print('CAUSAL: todo correcto')
