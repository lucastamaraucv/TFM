"""Metricas descriptivas de RG, GRU y CS10 en R43 con las predicciones ya guardadas (ensamble de 3 semillas y media por semilla). No entrena ni elige nada."""
import sys; sys.path[:0] = ['C:/tscmp/ext_micro']
import numpy as np, json, datos_micro, tia1s_modelo as TM; from sklearn.metrics import matthews_corrcoef as MCC, f1_score, balanced_accuracy_score as BA
z = np.load('C:/tscmp/out/ext_micro/EVALUACION_FINAL_pred.npz'); q = np.load('C:/datos_tslif/micro_prep/filas_fin.npz', allow_pickle=True); f = z['f']; y = q['Y'][f].astype(int); d = q['dd'][f]; R = {'filas': len(f), 'dias': len(np.unique(d)), 'proporcion_subidas': float(y.mean())}
sig = lambda v: 1/(1 + np.exp(-v.astype(np.float64)))
for n, k in (('RG', 'red'), ('GRU', 'gru'), ('CS10', 'cs')):
    F = []; dias = []
    for s in (101, 102, 103):
        v = z[f'{k}_s{s}'].astype(np.float64); p = sig(v) if v.min() < 0 or v.max() > 1 else v; h = (p >= .5).astype(int); b = np.minimum((p*10).astype(int), 9); F.append([TM.auc(y, p), (h == y).mean(), BA(y, h), f1_score(y, h), MCC(y, h), ((p - y)**2).mean(), -(y*np.log(p) + (1 - y)*np.log(1 - p)).mean(), sum((b == j).mean()*abs(p[b == j].mean() - y[b == j].mean()) for j in range(10) if (b == j).any())]); dias.append([TM.auc(y[d == j], p[d == j]) for j in np.unique(d)])
    F = np.array(F); D = np.mean(dias, 0); R[n] = dict(zip(('auc', 'exactitud', 'exactitud_balanceada', 'f1', 'mcc', 'brier', 'log_loss', 'ece'), F.mean(0).round(5).tolist())) | {'auc_min_max_semilla': [F[:, 0].min().round(5), F[:, 0].max().round(5)], 'auc_dia_min_media_max': [round(float(v), 4) for v in (D.min(), D.mean(), D.max())]}; R[n]['_d'] = D
R['dias_RG>CS10'] = int((R['RG']['_d'] > R['CS10']['_d']).sum()); R['dias_RG>GRU'] = int((R['RG']['_d'] > R['GRU']['_d']).sum()); [R[n].pop('_d') for n in ('RG', 'GRU', 'CS10')]; json.dump(R, open('C:/tscmp/out/ext_rg_tesis/METRICAS_RG_R43.json', 'w'), indent=1, default=float); print(json.dumps(R, indent=1, default=float))
