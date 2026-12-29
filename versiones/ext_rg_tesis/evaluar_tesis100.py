"""Evaluacion en R43 de las redes de la tesis con los datos de RG (02_protocolo_tesis100.md). Uso: evaluar_tesis100.py S  (solo la base)  |  evaluar_tesis100.py todas"""
import sys, os, json; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/src']
import numpy as np, torch, brazos as BZ, evaluar_cs as V, comun_cs as K, tia1s_modelo as TM, entrenar_r77 as E; torch.set_num_threads(int(os.environ.get('HILOS', 8))); O, OT, PQ = 'C:/tscmp/out/', 'C:/tscmp/out/ext_tesis100', 'C:/datos_tslif/micro_prep'; modo = sys.argv[1]; BR = {'S': ('S',), 'todas': ('S', 'A', 'Sp')}[modo]; SAL = f'{OT}/EVALUACION_{modo}.json'; assert not os.path.exists(SAL), 'ya evaluado'
NP = {'S': 16525, 'A': 21197, 'Sp': None}
for b in BR:
    for s in K.S5: j = K.leer(f'{OT}/{b}_s{s}/FIN.json'); h = [x['bce_val'] for x in j['historial']]; assert j['semilla'] == s and j['brazo'] == b and j['mejor_epoca'] == h.index(min(h)) + 1 and (NP[b] is None or j['parametros'] == NP[b]) and (len(h) == 80 or j['motivo_parada'] == 'paciencia'), (b, s)
X, S, nom, cand, dd, tr, va = E.cargar(); e = np.load(O + 'todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True); f = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); y = S['Y'][f].astype(np.float64); dias = np.unique(dd[f]); dp = np.searchsorted(dias, dd[f]); X21, FI, KF = np.load(PQ + '/X21.npy', mmap_mode='r'), np.load(PQ + '/fino2.npy', mmap_mode='r'), np.load(PQ + '/filas_fin.npz')['kf']
def ventanas(X, fin, T): w = np.asarray(fin)[:, None] + np.arange(-T + 1, 1)[None]; return torch.from_numpy(np.concatenate([X[w], np.asarray(X21[w])[..., 10:], np.asarray(FI[KF[w][..., None] + np.arange(-9, 1)]).reshape(*w.shape, 140).astype(np.float32)], -1))
TM.ventanas = ventanas; z = np.load(O + 'ext_micro/EVALUACION_FINAL_pred.npz'); assert np.array_equal(z['f'], f); pr = {('RG', s): z[f'red_s{s}'] for s in (101, 102, 103)}
for b in BR:
    for s in K.S5: r = BZ.hacer_red(b, 32, 161); r.load_state_dict(torch.load(f'{OT}/{b}_s{s}/pesos.pt', map_location='cpu'), strict=True); pr[b, s] = TM.predecir(r, X, f, 32); assert np.isfinite(pr[b, s]).all(); print(b, s, round(float(TM.auc(y, pr[b, s])), 5), flush=True)
a = {k: float(TM.auc(y, v)) for k, v in pr.items()}; G = V.boot(pr, y, dp, 28, 2, 10_000, 20270302); M = lambda d, m: np.mean([d[k] for k in d if k[0] == m], 0); R = {'auc': {f'{m}_s{s}': v for (m, s), v in a.items()}, 'media': {m: float(M(a, m)) for m in ('RG', *BR)}, 'contrastes': {}}
for p, q, u in (('RG', 'S', .001), ('A', 'S', .001), ('A', 'Sp', .0005), ('RG', 'A', None), ('RG', 'Sp', None)):
    if {p, q} <= {'RG', *BR}:
        ic = [float(v) for v in np.percentile(M(G, p) - M(G, q), (5/6, 100 - 5/6))]; d = R['media'][p] - R['media'][q]; fav = sum(a[p, s] > a[q, s] for s in K.S5) if p == 'A' else None; R['contrastes'][f'{p} - {q}'] = {'media': d, 'ic98_33': ic, 'favorables': fav, 'umbral': u} | ({'CUMPLE': bool(d >= u and ic[0] > 0 and (fav is None or fav >= 4))} if u else {})
K.guardar(SAL, R); print(json.dumps({k: R[k] for k in ('media', 'contrastes')}, indent=1), 'FIN_EVALUACION_TESIS100')
