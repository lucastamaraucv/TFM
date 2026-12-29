"""Paso 5 - Analisis final preregistrado (PREREG_V2): TS-LIF (S) frente a TIA-LIF-MS (A) con control de capacidad (Sp).
Se ejecuta DESPUES de entrenar todos los brazos. Predice las 100 000 filas fijas de prueba con cada punto de control (cache en ptest.npy), forma los ensambles y aplica el criterio.
Variables de entorno: DIR_PRUEBA (por defecto C:/tscmp/out/prueba), BOOT (replicas, por defecto 10000).
"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/src')
import brazos as BZ
import numpy as np
import torch
import tia1s_modelo as TM

DIRP = os.environ.get('DIR_PRUEBA', 'C:/tscmp/out/prueba')
BOOT = int(os.environ.get('BOOT', '10000'))
SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]
OUT = 'C:/tscmp/out'
torch.set_num_threads(14)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}
T = int(P['T'])

# ------------------------------------------------------------------ datos y filas de prueba fijas
dias_fn, cargar_fn = TM.fuente_datos('npz')
D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
X = np.ascontiguousarray(D['X'], dtype=np.float32)
S = TM.preparar_datos(D, T)
del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr = np.flatnonzero(cand & np.isin(dd, tr_d))
mu, sd = TM.ajustar_escalado(X, f_tr, np.random.default_rng(int(P['semilla'])))
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
z = np.load(OUT + '/modelo1_test.npz')
fte, yte, dia = z['fte'], z['yte'], z['dia']
ref = np.load(OUT + '/ms_sin24_preds.npz')                           # ExtraTrees, logistica y OBI en las mismas filas (paso 4)
assert (ref['fte'] == fte).all() and (ref['yte'] == yte).all()
log('filas de prueba:', len(fte), '| dias:', len(np.unique(dia)))

# ------------------------------------------------------------------ predicciones por brazo y semilla
def predecir_brazo(brazo, sem):
    d = f'{DIRP}/{brazo}_s{sem}'
    if not os.path.exists(d + '/FIN.json'): return None, None
    fin = json.load(open(d + '/FIN.json', encoding='utf-8'))
    if os.path.exists(d + '/ptest.npy'): return np.load(d + '/ptest.npy'), fin
    red = BZ.hacer_red(brazo, T); red.load_state_dict(torch.load(d + '/pesos.pt', map_location='cpu')); red.eval()
    t0 = time.time(); p = TM.predecir(red, X, fte, T); np.save(d + '/ptest.npy', p)
    log(f'predicho {brazo} s{sem}: AUC prueba {TM.auc(yte, p):.5f} ({time.time()-t0:.0f}s)')
    return p, fin

preds, fins = {}, {}
for b in ('A', 'S', 'Sp'):
    for s in SEEDS:
        p, fin = predecir_brazo(b, s)
        if p is not None: preds[(b, s)] = p; fins[(b, s)] = fin
sem_ok = [s for s in SEEDS if all((b, s) in preds for b in ('A', 'S'))]
log('semillas completas A y S:', sem_ok, '| con Sp:', [s for s in SEEDS if (('Sp', s) in preds)])

def ens(b, semillas): return np.mean([preds[(b, s)] for s in semillas], 0)

# ------------------------------------------------------------------ bootstrap por dias (completos o por bloques contiguos)
dias_u, dpos = np.unique(dia, return_inverse=True); nd = len(dias_u)
def boot_dif(pa, pb, semilla, bloque=1, B=BOOT):
    prep_a, prep_b = TM.preparar_auc(pa.astype(np.float64), yte), TM.preparar_auc(pb.astype(np.float64), yte)
    rng = np.random.default_rng(semilla); out = np.empty(B)
    for i in range(B):
        if bloque == 1: sel = rng.integers(0, nd, nd)
        else:
            nb = int(np.ceil(nd / bloque)); st = rng.integers(0, nd - bloque + 1, nb); sel = (st[:, None] + np.arange(bloque)[None, :]).ravel()[:nd]
        w = np.bincount(sel, minlength=nd)[dpos]
        out[i] = TM.auc_w(prep_a, w) - TM.auc_w(prep_b, w)
    return out

def ic(a): return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]

def evaluar(brazo_x, brazo_y, semillas, nombre):
    """Aplica el criterio preregistrado a X - Y."""
    ex, ey = ens(brazo_x, semillas), ens(brazo_y, semillas)
    dif = TM.auc(yte, ex) - TM.auc(yte, ey)
    por_semilla = {s: TM.auc(yte, preds[(brazo_x, s)]) - TM.auc(yte, preds[(brazo_y, s)]) for s in semillas}
    t0 = time.time()
    b1 = boot_dif(ex, ey, 20261029, 1); b7 = boot_dif(ex, ey, 20261030, 7)
    log(f'{nombre}: bootstrap {BOOT} + {BOOT} replicas en {time.time()-t0:.0f}s')
    ic1, ic7 = ic(b1), ic(b7)
    positivas = sum(1 for v in por_semilla.values() if v > 0); grave = any(v <= -0.005 for v in por_semilla.values())
    n = len(semillas); min_pos = int(np.ceil(0.8 * n)) if n >= 5 else n      # >= 4 de 5; con menos semillas, todas
    cumple = {'ic_inferior_>0': ic1[0] > 0, f'semillas_positivas_>={min_pos}_de_{n}': positivas >= min_pos, 'ninguna_<=-0.005': not grave, 'bloques_7d_ic_inferior_>0': ic7[0] > 0}
    if ic1[0] > 0 and all(cumple.values()): veredicto = 'MEJORA DETECTADA'
    elif ic1[0] > 0: veredicto = 'FAVORECIO A X CON EVIDENCIA SENSIBLE (semillas o remuestreo)'
    elif ic1[1] < 0: veredicto = 'X OBTUVO MENOR AUC'
    else: veredicto = 'NO SE DETECTO DIFERENCIA (el IC incluye 0)'
    return {'comparacion': nombre, 'dif_ensamble': dif, 'ic95_dias': ic1, 'ic95_bloques_7d': ic7, 'dif_por_semilla': {str(k): v for k, v in por_semilla.items()},
            'semillas_positivas': positivas, 'n_semillas': n, 'criterios': cumple, 'veredicto': veredicto, 'relevante_ic_inferior_>0.005': ic1[0] > 0.005}

res = {'preregistro': 'PREREG_V2_TS-LIF_VS_TIA-LIF-MS_1S.md', 'replicas': BOOT, 'semillas_A_S': sem_ok, 'n_filas': int(len(fte)), 'n_dias': int(nd)}
res['auc_por_brazo_y_semilla'] = {f'{b}_s{s}': TM.auc(yte, p) for (b, s), p in preds.items()}
res['entrenamiento'] = {f'{b}_s{s}': {k: f[k] for k in ('parametros', 'epocas_hechas', 'mejor_epoca', 'bce_val_mejor', 'auc_val_mejor', 'motivo_parada', 'estabilizado', 'tiempo_entreno_s')} for (b, s), f in fins.items()}
if sem_ok:
    res['auc_ensamble'] = {b: TM.auc(yte, ens(b, sem_ok)) for b in ('A', 'S')}
    res['A_menos_S'] = evaluar('A', 'S', sem_ok, 'TIA-LIF-MS - TS-LIF (base)')
    sem_sp = [s for s in sem_ok if ('Sp', s) in preds]
    if sem_sp:
        res['auc_ensamble_Sp'] = TM.auc(yte, ens('Sp', sem_sp))
        res['A_menos_Sp'] = evaluar('A', 'Sp', sem_sp, 'TIA-LIF-MS - TS-LIF ampliada (control de capacidad)')
    res['descriptivos_misma_prueba'] = {k: TM.auc(yte, ref[k]) for k in ('extratrees', 'logistica', 'obi')}
    ea = ens('A', sem_ok)
    res['dif_A_ensamble_menos_rivales'] = {k: TM.auc(yte, ea) - TM.auc(yte, ref[k]) for k in ('extratrees', 'logistica', 'obi')}
json.dump(res, open(f'{DIRP}/RESULTADO_FINAL.json', 'w', encoding='utf-8'), indent=1)

# ------------------------------------------------------------------ informe en markdown
L = ['# Resultado final preregistrado: TS-LIF frente a TIA-LIF-MS (BTC, 1 s)', '',
     f'Filas de prueba: {res["n_filas"]:,} en {res["n_dias"]} dias. Semillas completas A y S: {len(sem_ok)}. Replicas de bootstrap: {BOOT}. Es una replica historica (corte de prueba ya usado), no una confirmacion.', '',
     '## Entrenamiento (reglas: min 24 epocas, paciencia 10, tope 80)', '', '| Brazo y semilla | Parametros | Epocas | Mejor epoca | AUC val | Parada | Estabilizado | AUC prueba |', '|---|---|---|---|---|---|---|---|']
for (b, s) in sorted(preds, key=lambda k: (k[0], k[1])):
    f = fins[(b, s)]
    L.append(f'| {b} s{s} | {f["parametros"]:,} | {f["epocas_hechas"]} | {f["mejor_epoca"]} | {f["auc_val_mejor"]:.4f} | {f["motivo_parada"]} | {"si" if f["estabilizado"] else "NO"} | {res["auc_por_brazo_y_semilla"][f"{b}_s{s}"]:.4f} |')
L += ['', '## Contrastes', '']
for clave in ('A_menos_S', 'A_menos_Sp'):
    if clave in res:
        r = res[clave]
        L += [f'### {r["comparacion"]}', '', f'- Diferencia de AUC del ensamble: **{r["dif_ensamble"]:+.5f}**, IC95 por dias [{r["ic95_dias"][0]:+.5f}; {r["ic95_dias"][1]:+.5f}], por bloques de 7 dias [{r["ic95_bloques_7d"][0]:+.5f}; {r["ic95_bloques_7d"][1]:+.5f}]',
              f'- Por semilla: ' + ', '.join(f'{k[-4:]}: {v:+.5f}' for k, v in r['dif_por_semilla'].items()) + f' ({r["semillas_positivas"]} de {r["n_semillas"]} positivas)',
              f'- Criterios: ' + ', '.join(f'{k}: {"si" if v else "NO"}' for k, v in r['criterios'].items()), f'- **Veredicto: {r["veredicto"]}**. Relevancia practica (limite inferior > +0,005): {"si" if r["relevante_ic_inferior_>0.005"] else "no"}.', '']
if 'descriptivos_misma_prueba' in res:
    d = res['descriptivos_misma_prueba']; dd_ = res['dif_A_ensamble_menos_rivales']
    L += ['## Descriptivos (sin contraste)', '', f'AUC de ensamble A {res["auc_ensamble"]["A"]:.4f}, ensamble S {res["auc_ensamble"]["S"]:.4f}' + (f', ensamble Sp {res["auc_ensamble_Sp"]:.4f}' if 'auc_ensamble_Sp' in res else '') + '.',
          f'ExtraTrees {d["extratrees"]:.4f}, logistica {d["logistica"]:.4f}, regla OBI {d["obi"]:.4f}. A (ensamble) menos ExtraTrees {dd_["extratrees"]:+.4f}, menos logistica {dd_["logistica"]:+.4f}, menos OBI {dd_["obi"]:+.4f}.', '']
open(f'{DIRP}/INFORME_FINAL.md', 'w', encoding='utf-8').write('\n'.join(L))
log('FIN paso 5 |', {k: res[k]['veredicto'] for k in ('A_menos_S', 'A_menos_Sp') if k in res})
