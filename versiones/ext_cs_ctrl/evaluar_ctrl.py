"""Evaluacion unica de CS frente a CS-S y CS-Sp (00_protocolo_ctrl.md)."""
import sys, os, json; sys.path[:0] = ['C:/tscmp/ext_cs_ctrl', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, torch, evaluar_cs as V, red_ctrl as RC, comun_cs as K, entrenar_ctx as C, tia1s_modelo as TM, entrenar_r77 as E
O, OC = 'C:/tscmp/out/', 'C:/tscmp/out/ext_cs_ctrl'; SAL = OC + '/EVALUACION_ctrl.json'; assert not os.path.exists(SAL), 'ya evaluado'; torch.set_num_threads(8); S5 = K.S5; NP = {'CS': 10946, 'CS-S': 6881, 'CS-Sp': 10961}; D = lambda m, s: (K.O if m == 'CS' else OC) + f'/{m}_s{s}'
for m in NP:
    for s in S5: r = K.leer(D(m, s) + '/FIN.json'); b = [h['bce_val'] for h in r['historial']]; assert (r['brazo'], r['semilla'], r['parametros'], r['epocas']) == (m, s, NP[m], 60) and r['mejor_epoca'] == b.index(min(b)) + 1 and r['sha256_pesos'] == K.sha(D(m, s) + '/pesos.pt'), (m, s)
X, S, nom, cand, dd, tr, va = E.cargar(); e = np.load(O + 'todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True); f = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); y = S['Y'][f].astype(np.float64); dias = np.unique(dd[f]); dp = np.searchsorted(dias, dd[f]); assert len(f) == 200000 and len(dias) == 28
q = np.load('C:/tscmp/ext_cs/cuantiles_cs.npy'); pr, a, aud = {}, {}, {}; ant = K.leer(K.O + '/EVALUACION_final.json')['auc']
for m in NP:
    for s in S5:
        r = V.hacer('CS') if m == 'CS' else RC.hacer(m, q); r.load_state_dict(torch.load(D(m, s) + '/pesos.pt', map_location='cpu'), strict=True); pr[m, s] = TM.predecir(r, X, f, C.T); a[m, s] = float(TM.auc(y, pr[m, s])); assert np.isfinite(pr[m, s]).all()
        if m == 'CS': assert abs(a[m, s] - ant[f'CS_s{s}']) < 1e-6, 'CS no se reproduce'
        else: aud[f'{m}_s{s}'] = C.auditar(r, X, f, y)
        print(m, s, round(a[m, s], 5), flush=True)
for m in NP: pr['ens ' + m, 0] = np.mean([pr[m, s].astype(np.float64) for s in S5], 0)
G = V.boot(pr, y, dp, 28, 2, 10_000, 20270302); R = {'auc': {f'{m}_s{s}': v for (m, s), v in a.items()}, 'auc_media': {m: float(np.mean([a[m, s] for s in S5])) for m in NP}, 'ensamble': {m: float(TM.auc(y, pr['ens ' + m, 0])) for m in NP}, 'auditoria': aud, 'contrastes': {}}
for n, u in (('CS-S', .001), ('CS-Sp', .0005)):
    d = [a['CS', s] - a[n, s] for s in S5]; g = np.mean([G['CS', s] - G[n, s] for s in S5], 0); ic = [float(v) for v in np.percentile(g, (1.25, 98.75))]; R['contrastes']['CS - ' + n] = {'media': float(np.mean(d)), 'por_semilla': d, 'favorables': sum(x > 0 for x in d), 'ic97_5': ic, 'umbral': u, 'CUMPLE': bool(np.mean(d) >= u and sum(x > 0 for x in d) >= 4 and ic[0] > 0), 'dif_ensamble': R['ensamble']['CS'] - R['ensamble'][n]}
K.guardar(SAL, R); print(json.dumps({k: R[k] for k in ('auc_media', 'ensamble', 'contrastes')}, indent=1), 'FIN_EVALUACION_CTRL')
