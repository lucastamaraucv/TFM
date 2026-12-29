"""Paso 4 - Comparacion pareada en las MISMAS filas de prueba (100 000 segundos, 29 dias):
red con atencion (modelo 1) | misma red SIN atencion (MS_SIN, neuronas TS-LIF) | ExtraTrees | regresion logistica | regla OBI.
Bootstrap por dias completos (1000-2000 replicas), diferencias pareadas. Reproduce los rivales con la secuencia de sorteos del modelo 1 (validada: AUC de ET igual al del entrenamiento).
Uso: python paso4_comparar.py <carpeta_ms_sin> <etiqueta_salida> [hilos]
"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np
import torch
import tia1s_modelo as TM
import tiafix_atencion as TA
import tialif_2h_pruebas_atencion as PA

carpeta, etiqueta = sys.argv[1], sys.argv[2]
hilos = int(sys.argv[3]) if len(sys.argv) > 3 else 7
torch.set_num_threads(hilos)
OUT = 'C:/tscmp/out'
M1 = 'C:/datos_tslif/tia1s/modelo_1'
cfg = json.load(open(M1 + '/config.json', encoding='utf-8'))
met1 = json.load(open(M1 + '/metricas.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}
T = int(P['T']); sem = int(P['semilla'])
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)

dias_fn, cargar_fn = TM.fuente_datos('npz')
sel = TM.elegir_dias(dias_fn(), P['dias'])
D = cargar_fn(sel)
X = np.ascontiguousarray(D['X'], dtype=np.float32)
S = TM.preparar_datos(D, T)
del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr, f_va, f_te = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d, te_d))
rng = np.random.default_rng(sem)
mu, sd = TM.ajustar_escalado(X, f_tr, rng)
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fv = np.sort(rng.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
nv = min(int(P['ventanas']), len(f_tr))
for _ in range(int(met1['epocas_hechas'])): rng.choice(f_tr, nv, replace=False)
fte = np.sort(rng.choice(f_te, int(P['n_prueba_max']), replace=False))
z = np.load(OUT + '/modelo1_test.npz')
assert (fte == z['fte']).all(), 'las filas de prueba no coinciden con las del paso 1'
yte = z['yte']; dia = z['dia']; p_tia = z['p_tia']
log('filas de prueba identicas a las del paso 1: OK |', len(fte), 'filas,', len(np.unique(dia)), 'dias')

# --- red sin atencion
class NulaSinProyeccion(PA.Nula):
    def proyectar(self): pass
red = TA.RedTIAFix(len(TM.RASGOS), T=T, enc_ln=True); red.attn = NulaSinProyeccion()
red.load_state_dict(torch.load(f'{carpeta}/pesos.pt', map_location='cpu')); red.eval()
t0 = time.time(); p_sin = TM.predecir(red, X, fte, T); log(f'prediccion red sin atencion: {time.time()-t0:.0f}s')

# --- rivales (misma secuencia de sorteos que entrenar_modelo)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
Rte = TM.resumen_ventanas(X, fte, T)
fl = np.sort(rng.choice(f_tr, min(int(P['n_rival_log']), len(f_tr)), replace=False)); Rl = TM.resumen_ventanas(X, fl, T)
lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Rl, S['Y'][fl].astype(int)); p_log = lr.predict_proba(Rte)[:, 1]; del Rl
fe = np.sort(rng.choice(f_tr, min(int(P['n_rival_et']), len(f_tr)), replace=False)); Re = TM.resumen_ventanas(X, fe, T)
et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=50, max_features='sqrt', n_jobs=hilos, random_state=sem).fit(Re, S['Y'][fe].astype(int))
p_et = et.predict_proba(Rte)[:, 1]; del Re, et
obi = z['obi'].astype(np.float64)
punt = {'atencion': p_tia, 'sin_atencion': p_sin, 'extratrees': p_et, 'logistica': p_log, 'obi': obi}
A = {k: TM.auc(yte, v) for k, v in punt.items()}
for k, v in A.items(): log(f'AUC {k:<13} {v:.6f}')
log('control de reproduccion: ET aqui', f'{A["extratrees"]:.10f}', '| ET del entrenamiento de MS_SIN (metricas.json)', json.load(open(f'{carpeta}/metricas.json', encoding='utf-8'))['auc_et'])
np.savez_compressed(f'{OUT}/{etiqueta}_preds.npz', fte=fte, yte=yte, dia=dia, **punt)

B = 2000
bs_a = TM.bootstrap_dias(punt, yte, dia, B, sem + 7, ref='atencion')
bs_s = TM.bootstrap_dias({'sin_atencion': p_sin, 'extratrees': p_et, 'logistica': p_log, 'obi': obi}, yte, dia, B, sem + 8, ref='sin_atencion')
res = {'n_prueba': int(len(fte)), 'n_dias': int(len(np.unique(dia))), 'bootstrap': {'replicas': B, 'unidad': 'dia completo', 'ic': 'percentil 95 %', 'multiplicidad': 'sin correccion (exploratorio)'},
       'auc': A, 'auc_ic': {k: bs_a[f'{k}_ic'] for k in punt},
       'dif_atencion_menos': {k: {'dif': A['atencion'] - A[k], 'ic95': bs_a[f'dif_{k}_ic'], 'frac_rep_<=0': bs_a[f'dif_{k}_frac_rep_menor_o_igual_0']} for k in punt if k != 'atencion'},
       'dif_sin_atencion_menos': {k: {'dif': A['sin_atencion'] - A[k], 'ic95': bs_s[f'dif_{k}_ic'], 'frac_rep_<=0': bs_s[f'dif_{k}_frac_rep_menor_o_igual_0']} for k in ('extratrees', 'logistica', 'obi')},
       'ms_sin': json.load(open(f'{carpeta}/metricas.json', encoding='utf-8')).get('mejor_epoca'), 'carpeta_ms_sin': carpeta}
json.dump(res, open(f'{OUT}/{etiqueta}_comparacion.json', 'w', encoding='utf-8'), indent=1)
log('RESULTADO')
for k, v in res['dif_atencion_menos'].items(): log(f"  atencion - {k:<13} {v['dif']:+.5f}  IC95 [{v['ic95'][0]:+.5f}; {v['ic95'][1]:+.5f}]")
for k, v in res['dif_sin_atencion_menos'].items(): log(f"  sin_atencion - {k:<13} {v['dif']:+.5f}  IC95 [{v['ic95'][0]:+.5f}; {v['ic95'][1]:+.5f}]")
log('FIN paso 4')
