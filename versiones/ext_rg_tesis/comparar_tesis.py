"""Descriptivo (23/12/2026): RG frente a las redes de la tesis (A0 = con atencion, S = base TS-LIF, Sp = control) en las mismas 200 000 filas de R43. Pesos ya entrenados; no elige nada. Datos distintos: las de la tesis ven 10 variables por segundo; RG, 21 mas la rejilla de 100 ms."""
import sys, json; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/src']
import numpy as np, torch, brazos as BZ, evaluar_cs as V, comun_cs as K, entrenar_ctx as C, tia1s_modelo as TM, entrenar_r77 as E; torch.set_num_threads(4); O = 'C:/tscmp/out/'
X, S, nom, cand, dd, tr, va = E.cargar(); e = np.load(O + 'todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True); f = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); y = S['Y'][f].astype(np.float64); dias = np.unique(dd[f]); dp = np.searchsorted(dias, dd[f])
z = np.load(O + 'ext_micro/EVALUACION_FINAL_pred.npz'); ant = json.load(open(O + 'ext_micro/EVALUACION_FINAL.json', encoding='utf-8'))['auc']; pr = {('RG', s): z[f'red_s{s}'] for s in (101, 102, 103)}
assert np.array_equal(z['f'], f) and all(abs(TM.auc(y, pr['RG', s]) - ant[f'red_s{s}']) < 1e-9 for s in (101, 102, 103)), 'filas o etiquetas distintas'
r43 = json.load(open(O + 'ext_r43/EVALUACION_R43.json', encoding='utf-8'))['auc_por_modelo_semilla']; N = {'A0': 'A', 'S': 'S', 'Sp': 'Sp'}
for m, b in N.items():
    for s in K.S5: r = BZ.hacer_red(b, C.T); r.load_state_dict(torch.load(f'{O}todos/{b}_s{s}/pesos.pt', map_location='cpu'), strict=True); r.eval(); pr[m, s] = TM.predecir(r, X, f, C.T); print(m, s, round(float(TM.auc(y, pr[m, s])), 5), flush=True); assert m != 'A0' or abs(TM.auc(y, pr[m, s]) - r43[f'A0_s{s}']) < 1e-6
G = V.boot(pr, y, dp, 28, 2, 10_000, 20270302); M = lambda d, m: np.mean([d[k] for k in d if k[0] == m], 0); a = {k: float(TM.auc(y, v)) for k, v in pr.items()}; R = {'auc': {f'{m}_s{s}': v for (m, s), v in a.items()}, 'media': {m: float(M(a, m)) for m in ('RG', *N)}, 'dif': {}}
for p, q in (('RG', 'A0'), ('RG', 'S'), ('RG', 'Sp'), ('A0', 'S'), ('A0', 'Sp')): R['dif'][f'{p} - {q}'] = {'media': R['media'][p] - R['media'][q], 'ic95': [float(v) for v in np.percentile(M(G, p) - M(G, q), (2.5, 97.5))]}
K.guardar(O + 'ext_rg_tesis/COMPARACION_TESIS_R43.json', R); print(json.dumps({k: R[k] for k in ('media', 'dif')}, indent=1))
