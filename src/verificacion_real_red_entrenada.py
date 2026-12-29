"""Verificacion con DATOS REALES de la red ya entrenada (plan de verificacion, 29/11/2026). Solo lectura de pesos y datos; no entrena, no modifica nada de V2.
Fases (cada una guarda su resultado en C:/tscmp/out/verificacion_real/):
 1 manifiesto: SHA-256 de los 15 pesos.pt frente a PESOS_CONGELADOS_SHA256.txt (+ FIN.json presentes)
 2 parametros y epocas: carga estricta del checkpoint, parametros entrenables, epocas segun FIN.json
 3 validacion: reconstruye las 8 192 filas fijas de validacion (mismo procedimiento que el entrenamiento), compara con filas_validacion.npy, predice con los pesos y recalcula el AUC con sklearn
 4 cohortes: filas y etiquetas de prueba (modelo1_test.npz) frente a la reconstruccion desde los datos
 5 reproduccion de V2 desde los pesos (auditoria de reproducibilidad de un analisis YA registrado y cerrado): regenera probabilidades de prueba de las 15 redes, las compara con ptest.npy y recalcula AUC de ensamble y deltas con sklearn
Uso: python verificacion_real_red_entrenada.py [HILOS]"""
import sys, os, json, time, hashlib
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import brazos as BZ
import tia1s_modelo as TM
HILOS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
torch.set_num_threads(HILOS)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
OUT = 'C:/tscmp/out/verificacion_real'; os.makedirs(OUT, exist_ok=True)
DIRP = 'C:/tscmp/out/prueba'; SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]; BRAZOS = ('A', 'S', 'Sp')
R = {}
def guarda(n, x): json.dump(x, open(f'{OUT}/{n}.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as a:
        for b in iter(lambda: a.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
# ---- 1 manifiesto
cong = {}
for l in open('C:/tscmp/out/PESOS_CONGELADOS_SHA256.txt', encoding='utf-8'):
    h, ruta = l.split(None, 1); cong[os.path.basename(os.path.dirname(ruta.strip().replace('\\', '/')))] = h
m1 = []
for b in BRAZOS:
    for s in SEEDS:
        k = f'{b}_s{s}'; ruta = f'{DIRP}/{k}/pesos.pt'; h = sha(ruta)
        m1.append({'red': k, 'sha256_actual': h, 'sha256_congelado': cong.get(k), 'coincide': h == cong.get(k), 'FIN_json': os.path.exists(f'{DIRP}/{k}/FIN.json')})
R['1_manifiesto'] = {'redes': len(m1), 'todas_coinciden': all(x['coincide'] and x['FIN_json'] for x in m1), 'detalle': m1}
guarda('VERIF_MANIFIESTO', R['1_manifiesto']); log('1 manifiesto:', 'OK' if R['1_manifiesto']['todas_coinciden'] else 'DISCREPA', len(m1), 'redes')
# ---- datos
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia']); cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr, f_va, f_te = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d, te_d))
rng0 = np.random.default_rng(int(P['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
# ---- 2 parametros y epocas
m2 = []; redes = {}
for b in BRAZOS:
    for s in SEEDS:
        k = f'{b}_s{s}'; red = BZ.hacer_red(b, T); res = red.load_state_dict(torch.load(f'{DIRP}/{k}/pesos.pt', map_location='cpu'), strict=True); red.eval(); redes[k] = red
        fin = json.load(open(f'{DIRP}/{k}/FIN.json', encoding='utf-8'))
        m2.append({'red': k, 'parametros_modelo': BZ.parametros(red), 'parametros_FIN': fin['parametros'], 'epocas_FIN': fin['epocas_hechas'], 'mejor_epoca_FIN': fin['mejor_epoca'], 'parada': fin['motivo_parada'],
                   'carga_estricta_ok': True, 'parametros_coinciden': BZ.parametros(red) == fin['parametros']})
R['2_parametros_epocas'] = {'todas_ok': all(x['parametros_coinciden'] for x in m2), 'detalle': m2}; guarda('VERIF_ENTRENAMIENTO', R['2_parametros_epocas']); log('2 parametros/epocas:', 'OK' if R['2_parametros_epocas']['todas_ok'] else 'DISCREPA')
# ---- 3 validacion
fv_guard = np.load(f'{DIRP}/A_s{SEEDS[0]}/filas_validacion.npy')
igual_fv = bool(np.array_equal(fv, fv_guard)); y_v = S['Y'][fv]
m3 = {'filas_validacion_reconstruidas_iguales_a_las_guardadas': igual_fv, 'n_filas': int(len(fv)), 'todas_en_dias_de_validacion': bool(np.isin(dd[fv], va_d).all()), 'por_red': []}
for k, red in redes.items():
    p = TM.predecir(red, X, fv, T); auc_sk = float(roc_auc_score(y_v, p)); fin = json.load(open(f'{DIRP}/{k}/FIN.json', encoding='utf-8'))
    m3['por_red'].append({'red': k, 'auc_sklearn': auc_sk, 'auc_val_mejor_FIN': fin['auc_val_mejor'], 'dif_abs': abs(auc_sk - fin['auc_val_mejor']), 'ok_tol_1e-6': abs(auc_sk - fin['auc_val_mejor']) < 1e-6})
m3['todas_ok'] = igual_fv and all(x['ok_tol_1e-6'] for x in m3['por_red']); R['3_validacion'] = m3; guarda('VERIF_VALIDACION', m3)
log('3 validacion:', 'OK' if m3['todas_ok'] else 'DISCREPA', '| max dif AUC', max(x['dif_abs'] for x in m3['por_red']), '| filas iguales', igual_fv)
# ---- 4 cohortes
z = np.load('C:/tscmp/out/modelo1_test.npz'); fte, yte, dte = z['fte'], z['yte'], z['dia']
m4 = {'n_filas': int(len(fte)), 'n_dias_prueba_en_archivo': int(len(np.unique(dte))), 'filas_en_dias_de_prueba': bool(np.isin(dd[fte], te_d).all()), 'etiquetas_iguales_a_las_reconstruidas': bool(np.array_equal(yte, S['Y'][fte].astype(yte.dtype))),
      'filas_ordenadas_sin_repetir': bool((np.diff(fte) > 0).all()), 'filas_con_etiqueta_y_ventana_validas': bool(cand[fte].all()), 'dias_reconstruidos_prueba': int(len(te_d)), 'dia_del_archivo_coincide_con_dia_reconstruido': bool(np.array_equal(np.unique(dte), np.unique(dd[fte])))}
m4['todo_ok'] = all(v for k, v in m4.items() if isinstance(v, bool)) and m4['n_filas'] == 100000 and m4['n_dias_prueba_en_archivo'] == 29
R['4_cohortes'] = m4; guarda('VERIF_COHORTES', m4); log('4 cohortes:', 'OK' if m4['todo_ok'] else 'DISCREPA', m4)
# ---- 5 reproduccion de V2 desde los pesos
V2 = json.load(open(f'{DIRP}/RESULTADO_FINAL.json', encoding='utf-8')); m5 = {'por_red': [], 'nota': 'auditoria de reproducibilidad de V2 (analisis registrado y cerrado), mismas filas y pesos congelados'}
probs = {}
for k, red in redes.items():
    t0 = time.time(); p = TM.predecir(red, X, fte, T); probs[k] = p; guard = np.load(f'{DIRP}/{k}/ptest.npy')
    m5['por_red'].append({'red': k, 'auc_sklearn': float(roc_auc_score(yte, p)), 'auc_V2_json': V2['auc_por_brazo_y_semilla'][k], 'dif_prob_max_vs_ptest': float(np.abs(p - guard).max()), 'dif_auc_abs': abs(float(roc_auc_score(yte, p)) - V2['auc_por_brazo_y_semilla'][k]), 'seg': round(time.time() - t0)})
    log('  ', k, 'AUC', m5['por_red'][-1]['auc_sklearn'], 'dif prob max', m5['por_red'][-1]['dif_prob_max_vs_ptest'])
ens = {b: np.mean([probs[f'{b}_s{s}'] for s in SEEDS], 0) for b in BRAZOS}
a = {b: float(roc_auc_score(yte, ens[b])) for b in BRAZOS}
m5['auc_ensamble_recalculado'] = a; m5['auc_ensamble_V2_json'] = {'A': V2['auc_ensamble']['A'], 'S': V2['auc_ensamble']['S'], 'Sp': V2['auc_ensamble_Sp']}
m5['delta_A_menos_S'] = {'recalculado': a['A'] - a['S'], 'V2_json': V2['A_menos_S']['dif_ensamble']}; m5['delta_A_menos_Sp'] = {'recalculado': a['A'] - a['Sp'], 'V2_json': V2['A_menos_Sp']['dif_ensamble']}
m5['dif_max_auc_ensamble'] = max(abs(a['A'] - V2['auc_ensamble']['A']), abs(a['S'] - V2['auc_ensamble']['S']), abs(a['Sp'] - V2['auc_ensamble_Sp']))
m5['todo_ok_tol_1e-6'] = bool(m5['dif_max_auc_ensamble'] < 1e-6 and abs(m5['delta_A_menos_S']['recalculado'] - m5['delta_A_menos_S']['V2_json']) < 1e-6 and abs(m5['delta_A_menos_Sp']['recalculado'] - m5['delta_A_menos_Sp']['V2_json']) < 1e-6 and max(x['dif_auc_abs'] for x in m5['por_red']) < 1e-6)
R['5_reproduccion_V2'] = m5; guarda('VERIF_V2', m5); log('5 reproduccion V2:', 'OK' if m5['todo_ok_tol_1e-6'] else 'DISCREPA', a, '| dif max', m5['dif_max_auc_ensamble'])
guarda('VERIF_RESUMEN', {k: (v.get('todas_coinciden') if '1_' in k else v.get('todas_ok', v.get('todo_ok', v.get('todo_ok_tol_1e-6')))) for k, v in R.items()})
log('FIN', {k: (v.get('todas_coinciden') if '1_' in k else v.get('todas_ok', v.get('todo_ok', v.get('todo_ok_tol_1e-6')))) for k, v in R.items()})
