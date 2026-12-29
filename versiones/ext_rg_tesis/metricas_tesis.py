"""Metricas descriptivas en R43 (200 000 filas, 28 dias) de las redes de la tesis (S, Sp, A0), de TS-LIF-CTX-S y de S con los datos de RG, con la misma formula que metricas_rg.py.
Pesos ya entrenados. No entrena, no elige nada, no abre la prueba congelada. Cada AUC se comprueba contra el valor ya publicado."""
import sys, json, time; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/src']
import numpy as np, torch, brazos as BZ, evaluar_cs as V, comun_cs as K, entrenar_ctx as C, tia1s_modelo as TM, entrenar_r77 as E
from sklearn.metrics import matthews_corrcoef as MCC, f1_score, balanced_accuracy_score as BA
torch.set_num_threads(4); O = 'C:/tscmp/out/'; PQ = 'C:/datos_tslif/micro_prep'; SAL = O + 'ext_rg_tesis/METRICAS_TESIS_R43.json'
leer = lambda r: json.load(open(O + r, encoding='utf-8'))
X, S, nom, cand, dd, tr, va = E.cargar(); e = np.load(O + 'todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True)
f = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); y = S['Y'][f].astype(int); d = dd[f]; dias = np.unique(d)
z = np.load(O + 'ext_micro/EVALUACION_FINAL_pred.npz'); assert np.array_equal(z['f'], f)
sig = lambda v: 1/(1 + np.exp(-v.astype(np.float64)))
NOM = ('auc', 'exactitud', 'exactitud_balanceada', 'f1', 'mcc', 'brier', 'log_loss', 'ece')
A, D, R = {}, {}, {'filas': len(f), 'dias': len(dias), 'proporcion_subidas': float(y.mean())}


def medir(n, prs, ref, tol):
    F, dd_ = [], []
    for s, v in prs.items():
        v = np.asarray(v, np.float64); p = sig(v) if v.min() < 0 or v.max() > 1 else v; p = np.clip(p, 1e-7, 1 - 1e-7); h = (p >= .5).astype(int); b = np.minimum((p*10).astype(int), 9)
        F.append([TM.auc(y, p), (h == y).mean(), BA(y, h), f1_score(y, h), MCC(y, h), ((p - y)**2).mean(), -(y*np.log(p) + (1 - y)*np.log(1 - p)).mean(), sum((b == j).mean()*abs(p[b == j].mean() - y[b == j].mean()) for j in range(10) if (b == j).any())])
        assert abs(F[-1][0] - ref[s]) < tol, (n, s, F[-1][0], ref[s]); dd_.append([TM.auc(y[d == j], p[d == j]) for j in dias])
    F = np.array(F); A[n], D[n] = F, np.mean(dd_, 0)
    R[n] = dict(zip(NOM, F.mean(0).round(5).tolist())) | {'semillas': len(F), 'por_semilla': {str(s): dict(zip(NOM, x.round(5).tolist())) for s, x in zip(prs, F)}, 'auc_dia_min_media_max': [round(float(v), 4) for v in (D[n].min(), D[n].mean(), D[n].max())]}
    print(time.strftime('%H:%M:%S'), n, {k: R[n][k] for k in NOM}, flush=True)


def predecir(hacer, ruta, X):
    import os; os.makedirs(O + 'ext_rg_tesis/pred_tesis', exist_ok=True); c = O + 'ext_rg_tesis/pred_tesis/' + '_'.join(ruta.split('/')[-3:-1]) + '.npy'
    if os.path.exists(c): return np.load(c)
    r = hacer(); r.load_state_dict(torch.load(ruta, map_location='cpu'), strict=True); r.eval(); v = TM.predecir(r, X, f, 32); np.save(c, v); print(time.strftime('%H:%M:%S'), c[-24:], flush=True); return v


m = leer('ext_micro/EVALUACION_FINAL.json')['auc']; T = leer('ext_rg_tesis/COMPARACION_TESIS_R43.json')['auc']
medir('RG', {s: z[f'red_s{s}'] for s in (101, 102, 103)}, {s: m[f'red_s{s}'] for s in (101, 102, 103)}, 1e-6)
medir('GRU', {s: z[f'gru_s{s}'] for s in (101, 102, 103)}, {s: m[f'gru_s{s}'] for s in (101, 102, 103)}, 1e-6)
for n, b in (('S', 'S'), ('Sp', 'Sp'), ('A0', 'A')): medir(n, {s: predecir(lambda: BZ.hacer_red(b, 32), f'{O}todos/{b}_s{s}/pesos.pt', X) for s in K.S5}, {s: T[f'{n}_s{s}'] for s in K.S5}, 1e-5)
cs = leer('ext_cs/EVALUACION_final.json'); print([k for k in cs][:12], flush=True); ac = cs['auc']
medir('CS', {s: predecir(lambda: V.hacer('CS'), f'{O}ext_cs/CS_s{s}/pesos.pt', X) for s in K.S5}, {s: ac[f'CS_s{s}'] for s in K.S5}, 1e-5)
X21, FI, KF = np.load(PQ + '/X21.npy', mmap_mode='r'), np.load(PQ + '/fino2.npy', mmap_mode='r'), np.load(PQ + '/filas_fin.npz')['kf']
def ventanas(X, fin, T): w = np.asarray(fin)[:, None] + np.arange(-T + 1, 1)[None]; return torch.from_numpy(np.concatenate([X[w], np.asarray(X21[w])[..., 10:], np.asarray(FI[KF[w][..., None] + np.arange(-9, 1)]).reshape(*w.shape, 140).astype(np.float32)], -1))
TM.ventanas = ventanas; t1 = leer('ext_tesis100/EVALUACION_S.json')['auc']
medir('S_datosRG', {s: predecir(lambda: BZ.hacer_red('S', 32, 161), f'{O}ext_tesis100/S_s{s}/pesos.pt', X) for s in K.S5}, {s: t1[f'S_s{s}'] for s in K.S5}, 1e-5)
R['dias_a_favor'] = {f'{a} > {b}': int((D[a] > D[b]).sum()) for a, b in (('RG', 'S'), ('RG', 'Sp'), ('RG', 'A0'), ('RG', 'S_datosRG'), ('RG', 'GRU'), ('A0', 'S'), ('A0', 'Sp'), ('CS', 'S'), ('CS', 'Sp'), ('CS', 'A0'))}
K.guardar(SAL, R); print(json.dumps(R['dias_a_favor'], indent=1), 'FIN_METRICAS')
