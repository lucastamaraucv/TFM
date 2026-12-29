"""Referentes triviales EN VALIDACION (aviso 3 del tutor): clase mayoritaria fijada en entrenamiento y persistencia de la direccion anterior.
Analisis ADICIONAL descriptivo. No usa la prueba. No toca la red ni los criterios de V2. Las filas son las mismas 8 192 filas fijas de validacion de V2
(y, como segunda cifra, todas las filas candidatas de los dias de validacion).
 - mayoritaria: clase mas frecuente en las filas de ENTRENAMIENTO con etiqueta; puntuacion constante (AUC 0,5 por definicion); acierto = proporcion de esa clase en validacion.
 - persistencia_1s: predice la direccion del segundo anterior (d1[g-1]); si no cambio, sin prediccion (puntuacion 0,5).
 - persistencia_ultima: predice la ultima direccion NO nula de los 31 segundos anteriores (disponible en el instante g); si no hay, sin prediccion.
Uso: python referentes_triviales_validacion.py"""
import sys, os, json, glob
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np
import tia1s_modelo as TM

cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])
dias_fn, cargar_fn = TM.fuente_datos('npz')
D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
S = TM.preparar_datos(D, T); del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr = np.flatnonzero(cand & np.isin(dd, tr_d)); f_va = np.flatnonzero(cand & np.isin(dd, va_d))
fv = np.load('C:/tscmp/out/prueba/A_s20261022/filas_validacion.npy')
for s in (20262022, 20263022, 20264022, 20265022):                      # las filas fijas deben ser las mismas en todas las semillas
    assert np.array_equal(fv, np.load(f'C:/tscmp/out/prueba/A_s{s}/filas_validacion.npy'))
assert np.isin(fv, f_va).all()
d1 = S['d1']; v1 = S['v1']; Y = S['Y']
clase_may = 1.0 if Y[f_tr].mean() >= 0.5 else 0.0
prop_train = float(Y[f_tr].mean())

def puntuaciones(filas):
    prev = d1[filas - 1]; vp = v1[filas - 1]
    s1 = np.where(vp & (prev > 0), 1.0, np.where(vp & (prev < 0), 0.0, 0.5))
    idx = filas[:, None] + np.arange(-T + 1, 0)[None, :]               # 31 segundos anteriores (contiguos: ok garantiza T segundos del mismo dia)
    W = d1[idx]; V = v1[idx] & (W != 0)
    ult = np.where(V.any(1), V.shape[1] - 1 - np.argmax(V[:, ::-1], 1), -1)
    val = np.where(ult >= 0, W[np.arange(len(filas)), np.maximum(ult, 0)], 0.0)
    s2 = np.where(val > 0, 1.0, np.where(val < 0, 0.0, 0.5))
    return s1, s2

def metricas(filas, nombre):
    y = Y[filas]; s1, s2 = puntuaciones(filas)
    out = {'conjunto': nombre, 'n_filas': int(len(filas)), 'n_dias': int(len(np.unique(dd[filas]))), 'proporcion_subidas': float(y.mean())}
    out['mayoritaria'] = {'clase_fijada_en_entrenamiento': int(clase_may), 'auc': 0.5, 'acierto': float((y == clase_may).mean())}
    for k, s in (('persistencia_1s', s1), ('persistencia_ultima', s2)):
        pred = s != 0.5
        out[k] = {'auc': float(TM.auc(y, s)), 'cobertura': float(pred.mean()), 'acierto_en_cubiertas': float(((s[pred] > 0.5) == (y[pred] > 0.5)).mean()) if pred.any() else None}
    return out

res = {'proporcion_subidas_entrenamiento': prop_train, 'clase_mayoritaria': int(clase_may), 'dias': {'entrenamiento': len(tr_d), 'validacion': len(va_d), 'prueba_no_usada': len(te_d)},
       'validacion_8192_filas_fijas': metricas(fv, '8192 filas fijas de validacion (las de V2)'), 'validacion_todas_candidatas': metricas(f_va, 'todas las filas candidatas de validacion')}
aucs = {}
for b in ('A', 'S', 'Sp'):
    v = [json.load(open(f'C:/tscmp/out/prueba/{b}_s{s}/FIN.json'))['auc_val_mejor'] for s in (20261022, 20262022, 20263022, 20264022, 20265022)]
    aucs[b] = {'auc_validacion_por_semilla': v, 'media': float(np.mean(v))}
res['redes_auc_validacion_(registro_V2)'] = aucs
os.makedirs('C:/tscmp/out/referentes_triviales', exist_ok=True)
json.dump(res, open('C:/tscmp/out/referentes_triviales/resultado.json', 'w', encoding='utf-8'), indent=1)
print(json.dumps(res, indent=1))
