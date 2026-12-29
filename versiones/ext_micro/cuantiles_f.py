import sys; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import numpy as np, torch, entrenar_micro as EM, red_micro as RM
D = EM.Datos(); f = np.sort(np.random.default_rng(5).choice(D.ft, 200_000, replace=False)); r = RM.MR2(D.q9, np.tile(np.arange(5.)[None], (56, 1))); S = np.concatenate([r.senales(D.lote(f[a:a + 5000])[1]).numpy() for a in range(0, len(f), 5000)]); q = np.quantile(S.astype(np.float64), [.01, .25, .5, .75, .99], axis=0).T.astype(np.float32)
for i in range(len(q)):                                                                   # canales casi discretos: evita tramos de anchura cero
    if (np.diff(q[i]) < 1e-2).any(): q[i] = np.linspace(q[i, 0], max(q[i, -1], q[i, 0] + .1), 5)
np.save('C:/datos_tslif/micro_prep/qf.npy', q); print(q.round(2)[:16])
