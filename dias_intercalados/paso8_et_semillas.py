"""Mejora 3: ExtraTrees con 5 semillas (como las redes). Mismas 150 000 filas de ajuste, mismos hiperparametros; varia solo random_state (las 5 semillas de V2).
Puntua el ensamble (promedio de probabilidades) en las filas de prueba de V2 y en las filas de V5 (v5_preds.npz). Ejecutar DESPUES de V2/V3/V5 (no compite por CPU)."""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np
import tia1s_modelo as TM
from sklearn.ensemble import ExtraTreesClassifier
OUT = 'C:/tscmp/out'; SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]; HILOS = int(os.environ.get('HILOS', '6'))
M1 = 'C:/datos_tslif/tia1s/modelo_1'; cfg = json.load(open(M1 + '/config.json', encoding='utf-8')); met1 = json.load(open(M1 + '/metricas.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T']); sem = int(P['semilla']); log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia']); cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr, f_va, f_te = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d, te_d))
rng = np.random.default_rng(sem); mu, sd = TM.ajustar_escalado(X, f_tr, rng); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
rng.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False); nv = min(int(P['ventanas']), len(f_tr))
for _ in range(int(met1['epocas_hechas'])): rng.choice(f_tr, nv, replace=False)
fte = np.sort(rng.choice(f_te, int(P['n_prueba_max']), replace=False)); z = np.load(OUT + '/modelo1_test.npz'); assert (fte == z['fte']).all(); yte = z['yte']
rng.choice(f_tr, min(int(P['n_rival_log']), len(f_tr)), replace=False)
fe = np.sort(rng.choice(f_tr, min(int(P['n_rival_et']), len(f_tr)), replace=False)); Re = TM.resumen_ventanas(X, fe, T); Rte = TM.resumen_ventanas(X, fte, T); ye = S['Y'][fe].astype(int)
v5 = np.load(OUT + '/v5_preds.npz') if os.path.exists(OUT + '/v5_preds.npz') else None; res = {'auc_v2_por_semilla': {}, 'auc_v5_por_semilla': {}}; pt = []; pv = []
if v5 is not None:
    import glob; TM.DIR_NPZ = 'C:/datos_tslif/seg_impares'; dias_imp = sorted(os.path.basename(f)[:10] for f in glob.glob(TM.DIR_NPZ + '/*.npz'))
    Di = TM._npz_cargar(dias_imp); Xi = np.ascontiguousarray(Di['X'], dtype=np.float32); TM.aplicar_escalado(Xi, mu, sd, TM.CLIP_Z, en_sitio=True); Si = TM.preparar_datos(Di, T); Rv = TM.resumen_ventanas(Xi, v5['fin'], T)
    assert (Si['Y'][v5['fin']].astype(int) == v5['y']).all(), 'etiquetas de V5 distintas'
for s in SEEDS:
    et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=50, max_features='sqrt', n_jobs=HILOS, random_state=s).fit(Re, ye)
    p = et.predict_proba(Rte)[:, 1]; pt.append(p); res['auc_v2_por_semilla'][str(s)] = TM.auc(yte, p)
    if v5 is not None: q = et.predict_proba(Rv)[:, 1]; pv.append(q); res['auc_v5_por_semilla'][str(s)] = TM.auc(v5['y'], q)
    log('ET semilla', s, res['auc_v2_por_semilla'][str(s)])
res['auc_v2_ensamble'] = TM.auc(yte, np.mean(pt, 0)); np.savez_compressed(f'{OUT}/et5_preds.npz', v2=np.mean(pt, 0), **({'v5': np.mean(pv, 0)} if pv else {}))
if pv: res['auc_v5_ensamble_todos_los_dias'] = TM.auc(v5['y'], np.mean(pv, 0))
json.dump(res, open(f'{OUT}/ET5_RESULTADO.json', 'w', encoding='utf-8'), indent=1); log('FIN', json.dumps(res))
