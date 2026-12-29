"""V5 - evaluacion historica adicional a 1 s en dias impares, modelos V2 congelados (PREREG_V5_DIAS_NO_USADOS_1S.md + Enmienda 2 de muestreo).
Se ejecuta SOLO tras cerrar V2. Reproduce escalado y ExtraTrees de V2 (mismas secuencias de sorteos que paso4), predice con A/S/Sp de las 5 semillas y contrasta por estrato.
Muestreo (Enmienda 2, fijado antes de puntuar): 3448 filas validas por dia (=100000/29, igual densidad que V2), semilla 20261127. Bootstrap: por dia y por bloques de 7 dias de calendario (cluster)."""
import sys, os, json, time, glob
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch
import brazos as BZ
import tia1s_modelo as TM
DIRP = os.environ.get('DIR_PRUEBA', 'C:/tscmp/out/prueba'); BOOT = int(os.environ.get('BOOT', '10000'))
SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]; OUT = 'C:/tscmp/out'; DIR_IMP = 'C:/datos_tslif/seg_impares'; N_DIA = 3448
torch.set_num_threads(14); log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
M1 = 'C:/datos_tslif/tia1s/modelo_1'; cfg = json.load(open(M1 + '/config.json', encoding='utf-8')); met1 = json.load(open(M1 + '/metricas.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T']); sem = int(P['semilla'])
# ---- pares: escalado y ExtraTrees de V2 (misma secuencia de sorteos que paso4)
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia']); cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr, f_va, f_te = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d, te_d))
rng = np.random.default_rng(sem); mu, sd = TM.ajustar_escalado(X, f_tr, rng); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
rng.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False); nv = min(int(P['ventanas']), len(f_tr))
for _ in range(int(met1['epocas_hechas'])): rng.choice(f_tr, nv, replace=False)
fte_v2 = np.sort(rng.choice(f_te, int(P['n_prueba_max']), replace=False)); z = np.load(OUT + '/modelo1_test.npz'); assert (fte_v2 == z['fte']).all()
rng.choice(f_tr, min(int(P['n_rival_log']), len(f_tr)), replace=False)
from sklearn.ensemble import ExtraTreesClassifier
fe = np.sort(rng.choice(f_tr, min(int(P['n_rival_et']), len(f_tr)), replace=False)); Re = TM.resumen_ventanas(X, fe, T)
et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=50, max_features='sqrt', n_jobs=14, random_state=sem).fit(Re, S['Y'][fe].astype(int)); del Re
chk = TM.auc(z['yte'], et.predict_proba(TM.resumen_ventanas(X, fte_v2, T))[:, 1]); ref = np.load(OUT + '/ms_sin24_preds.npz')
assert abs(chk - TM.auc(ref['yte'], ref['extratrees'])) < 1e-9, 'el ExtraTrees reproducido no coincide con el de V2'
log('ExtraTrees reproducido (AUC V2 prueba):', chk); del X, S
# ---- impares
TM.DIR_NPZ = DIR_IMP; dias_imp = sorted(os.path.basename(f)[:10] for f in glob.glob(DIR_IMP + '/*.npz'))
Di = TM._npz_cargar(dias_imp); Xi = np.ascontiguousarray(Di['X'], dtype=np.float32); obi_i = Xi[:, TM.I_OBI].copy(); Si = TM.preparar_datos(Di, T)
TM.aplicar_escalado(Xi, mu, sd, TM.CLIP_Z, en_sitio=True)
cand_i = np.flatnonzero(Si['ok'] & Si['lab']); nombres = [str(n)[:10] for n in Si['nombres']]; dia_f = np.array(nombres)[Si['dcod'][cand_i]]
r2 = np.random.default_rng(20261127); sel = []
for d in dias_imp:
    idx = cand_i[dia_f == d]
    if len(idx): sel.append(np.sort(r2.choice(idx, min(N_DIA, len(idx)), replace=False)))
fin = np.concatenate(sel); y = Si['Y'][fin].astype(int); dia_s = np.array(nombres)[Si['dcod'][fin]]
log('filas V5:', len(fin), '| dias:', len(np.unique(dia_s)))
pred = {}
for b in ('A', 'S', 'Sp'):
    for s in SEEDS:
        d = f'{DIRP}/{b}_s{s}'
        if not os.path.exists(d + '/FIN.json'): continue
        red = BZ.hacer_red(b, T); red.load_state_dict(torch.load(d + '/pesos.pt', map_location='cpu')); red.eval()
        t0 = time.time(); pred[(b, s)] = TM.predecir(red, Xi, fin, T); log(f'predicho {b} s{s} ({time.time()-t0:.0f}s) AUC {TM.auc(y, pred[(b, s)]):.5f}')
p_et = et.predict_proba(TM.resumen_ventanas(Xi, fin, T))[:, 1]; p_obi = obi_i[fin].astype(np.float64)
np.savez_compressed(f'{OUT}/v5_preds.npz', fin=fin, y=y, dia=dia_s, et=p_et, obi=p_obi, **{f'{b}_{s}': p for (b, s), p in pred.items()})
# ---- estratos y contrastes
ESTR = {'primario_>=2024-01-16': lambda d: d >= '2024-01-16', 'secundario_2023-12-11_a_2024-01-14': lambda d: '2023-12-11' <= d <= '2024-01-14', 'interpolacion_<=2023-12-09': lambda d: d <= '2023-12-09'}
def ic(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
def boot(pa, pb, yy, dias, bloque, B, seed):
    du = np.unique(dias); pos = np.searchsorted(du, dias); n = len(du)
    cal = (np.array([np.datetime64(d) for d in du]) - np.datetime64(du[0])).astype(int)
    blq = cal // 7 if bloque else np.arange(n); ub = np.unique(blq); bpos = np.searchsorted(ub, blq)[pos]; nb = len(ub)
    A, Bp = TM.preparar_auc(pa.astype(np.float64), yy), TM.preparar_auc(pb.astype(np.float64), yy); r = np.random.default_rng(seed); o = np.empty(B)
    for i in range(B):
        w = np.bincount(r.integers(0, nb, nb), minlength=nb)[bpos]; o[i] = TM.auc_w(A, w) - TM.auc_w(Bp, w)
    return o
def contraste(m, px, py, nom, semillas):
    ex, ey = np.mean([pred[(px, s)][m] for s in semillas], 0), np.mean([pred[(py, s)][m] for s in semillas], 0); yy, dd_ = y[m], dia_s[m]
    ps = {s: TM.auc(yy, pred[(px, s)][m]) - TM.auc(yy, pred[(py, s)][m]) for s in semillas}; dif = TM.auc(yy, ex) - TM.auc(yy, ey)
    i1, i7 = ic(boot(ex, ey, yy, dd_, False, BOOT, 20261201)), ic(boot(ex, ey, yy, dd_, True, BOOT, 20261202)); pos_ = sum(v > 0 for v in ps.values()); n = len(semillas)
    ok = {'ic_inferior_>0': i1[0] > 0, 'semillas_positivas_>=4_de_5': pos_ >= (4 if n >= 5 else n), 'ninguna_<=-0.005': not any(v <= -0.005 for v in ps.values()), 'bloques_7d_ic_inferior_>0': i7[0] > 0}
    v = 'FAVORABLE' if all(ok.values()) else ('X OBTUVO MENOR AUC' if i1[1] < 0 else 'SIN VENTAJA DETECTADA (IC incluye 0 o criterios no cumplidos)')
    return {'comparacion': nom, 'dif': dif, 'ic95_dias': i1, 'ic95_bloques_7d': i7, 'por_semilla': {str(k): w for k, w in ps.items()}, 'criterios': ok, 'veredicto': v}
sem_ok = [s for s in SEEDS if ('A', s) in pred and ('S', s) in pred]; res = {'prereg': 'PREREG_V5', 'filas': int(len(fin)), 'semillas': sem_ok, 'replicas': BOOT, 'estratos': {}}
for nom, f in ESTR.items():
    m = np.array([f(d) for d in dia_s]); nd = len(np.unique(dia_s[m])); r = {'dias': int(nd), 'filas': int(m.sum())}
    if nd < 20 and nom.startswith('primario'): r['veredicto'] = 'INSUFICIENTE (<20 dias)'
    elif m.sum():
        r['auc'] = {b: TM.auc(y[m], np.mean([pred[(b, s)][m] for s in sem_ok], 0)) for b in ('A', 'S')}; r['auc']['extratrees'] = TM.auc(y[m], p_et[m]); r['auc']['obi'] = TM.auc(y[m], p_obi[m])
        r['A_menos_S'] = contraste(m, 'A', 'S', 'A - S', sem_ok)
        if r['A_menos_S']['veredicto'] == 'FAVORABLE' and all(('Sp', s) in pred for s in sem_ok): r['A_menos_Sp'] = contraste(m, 'A', 'Sp', 'A - Sp (jerarquico)', sem_ok)
        r['A_menos_ExtraTrees_descriptivo'] = r['auc']['A'] - r['auc']['extratrees']
    res['estratos'][nom] = r; log(nom, json.dumps({k: v for k, v in r.items() if k != 'A_menos_S'}))
json.dump(res, open(f'{OUT}/V5_RESULTADO.json', 'w', encoding='utf-8'), indent=1); log('FIN V5')
