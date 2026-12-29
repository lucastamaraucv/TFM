"""Recalculo INDEPENDIENTE de los referentes triviales en validacion: otra implementacion (numpy puro para las reglas, scikit-learn para el AUC), sin usar TM.auc ni el guion original.
Compara con C:/tscmp/out/referentes_triviales/resultado.json. Solo validacion; no toca la prueba. Resultado: C:/tscmp/out/verificacion_real/VERIF_CONTROLES.json"""
import sys, os, json
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np
from sklearn.metrics import roc_auc_score
import tia1s_modelo as TM
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
t = np.asarray(D['t_ms'], np.int64); d1 = np.asarray(D['d1'], np.float64); v1 = np.asarray(D['valido1']).astype(bool) & np.isfinite(d1); dia = np.asarray(D['dia'])
S = TM.preparar_datos(D, T); del D
tr, va, te, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
# reconstruccion propia de la elegibilidad: ventana de T segundos contiguos del mismo dia y etiqueta valida no nula (d1 != 0)
n = len(t); ok = np.zeros(n, bool); ok[T - 1:] = (t[T - 1:] - t[:n - T + 1] == (T - 1) * 1000) & (S['dcod'][T - 1:] == S['dcod'][:n - T + 1])
cand = ok & v1 & (d1 != 0); y = (d1 > 0).astype(int)
f_tr = np.flatnonzero(cand & np.isin(S['dcod'], tr)); f_va = np.flatnonzero(cand & np.isin(S['dcod'], va))
fv = np.load('C:/tscmp/out/prueba/A_s20261022/filas_validacion.npy')
clase = int(y[f_tr].mean() >= 0.5)
def ultima_no_nula(filas):
    s = np.full(len(filas), 0.5)
    for j, g in enumerate(filas):
        w = d1[g - T + 1:g]; vv = v1[g - T + 1:g] & (w != 0)
        idx = np.flatnonzero(vv)
        if len(idx): s[j] = 1.0 if w[idx[-1]] > 0 else 0.0
    return s
def previo(filas):
    p = d1[filas - 1]; vp = v1[filas - 1]; return np.where(vp & (p > 0), 1.0, np.where(vp & (p < 0), 0.0, 0.5))
def metricas(filas):
    yy = y[filas]; out = {'n': int(len(filas)), 'mayoritaria_acierto': float((yy == clase).mean()), 'mayoritaria_auc': float(roc_auc_score(yy, np.zeros(len(yy))))}
    for k, f in (('persistencia_1s', previo), ('persistencia_ultima', ultima_no_nula)):
        s = f(filas); c = s != 0.5; out[k] = {'auc': float(roc_auc_score(yy, s)), 'cobertura': float(c.mean()), 'acierto_cubiertas': float(((s[c] > 0.5) == (yy[c] == 1)).mean())}
    return out
mine = {'8192': metricas(fv), 'todas': metricas(f_va)}; ref = json.load(open('C:/tscmp/out/referentes_triviales/resultado.json', encoding='utf-8'))
rr = {'8192': ref['validacion_8192_filas_fijas'], 'todas': ref['validacion_todas_candidatas']}
dif = []
for k in mine:
    dif += [abs(mine[k]['mayoritaria_acierto'] - rr[k]['mayoritaria']['acierto'])]
    for q in ('persistencia_1s', 'persistencia_ultima'):
        dif += [abs(mine[k][q]['auc'] - rr[k][q]['auc']), abs(mine[k][q]['cobertura'] - rr[k][q]['cobertura']), abs(mine[k][q]['acierto_cubiertas'] - rr[k][q]['acierto_en_cubiertas'])]
res = {'recalculo_independiente': mine, 'registrado': rr, 'proporcion_subidas_entrenamiento_recalculada': float(y[f_tr].mean()), 'proporcion_registrada': ref['proporcion_subidas_entrenamiento'],
       'filas_candidatas_validacion_recalculadas': int(len(f_va)), 'dif_max': float(max(dif)), 'ok_tol_1e-9': bool(max(dif) < 1e-9), 'n_filas_8192_en_validacion': bool(np.isin(fv, f_va).all())}
os.makedirs('C:/tscmp/out/verificacion_real', exist_ok=True)
json.dump(res, open('C:/tscmp/out/verificacion_real/VERIF_CONTROLES.json', 'w', encoding='utf-8'), indent=1)
print(json.dumps({k: res[k] for k in ('dif_max', 'ok_tol_1e-9', 'filas_candidatas_validacion_recalculadas', 'n_filas_8192_en_validacion')}, indent=1))
