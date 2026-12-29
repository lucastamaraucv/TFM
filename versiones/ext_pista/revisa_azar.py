"""¿Las respuestas inventadas se relacionan con las monedas o con los datos? Si el sorteo es limpio, todo da 0,500."""
import os, sys; os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy'); sys.path[:0] = ['C:/tscmp/ext_pista', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, torch, red_micro as RM, redes_rg2, entrenar_micro as T, tia1s_modelo as TM, monedas as M
P = 'C:/datos_tslif/micro_corte/c3'; T.P, T.FIL = P, 'filas_fin.npz'; RM._qf = lambda: np.load(P + '/qf.npy'); D = M.poner(T.Datos, 'N3q20', inventadas=True); D.ne1 = 21; torch.set_num_threads(6)
A = lambda y, z: float(TM.auc(np.asarray(y, float), np.asarray(z, float)))
for nom, f in (('entrenar', D.ft), ('evaluar', D.fm)):
    b, L = M.sorteo(f, 3); y = D.Y[f]; e = .289*2/np.sqrt(len(f)); print(nom, len(f), 'filas; error típico', round(e, 5), '| respuesta y monedas:', [round(A(y, b[:, k]), 4) for k in range(4)], '| respuesta y sitios:', [round(A(y, L[:, k]), 4) for k in range(4)], '| entre monedas:', [round(A(b[:, i], b[:, j]), 4) for i in range(4) for j in range(i)], '| respuesta y dato real:', round(A(y, D.Yreal[f]), 4), '| filas vecinas:', round(A(y[1:], y[:-1]), 4))
g = np.sort(np.random.default_rng(3).choice(D.fm, 200_000, replace=False)); h = np.sort(np.random.default_rng(3).choice(np.setdiff1d(D.ft, D.fp), 200_000, replace=False))
for n in ('RG', 'GRU2eg'):
    r = RM.CATALOGO[n](D.q9); r.load_state_dict(torch.load(f'C:/tscmp/out/ext_pista_ensayo/N3q20_{n}_s301.pt')); print(n, 'con respuestas al azar | días de evaluación', round(A(D.Y[g], T.predecir(r, D, g)['z']), 4), '| otras filas de entrenamiento', round(A(D.Y[h], T.predecir(r, D, h)['z']), 4), '| error típico 0,0013', flush=True)
