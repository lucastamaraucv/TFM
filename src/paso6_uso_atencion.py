"""Paso 6 - Fase 1 del plan de uso de la atencion (PREREG_V3_USO_ATENCION): intervenciones SOLO en la rama de atencion de la red con atencion (brazo A),
con las demas rutas hacia el logit fijas. Condiciones sobre los pesos entrenados (sin reentrenar):
  base | uniforme k=10 | permutada k=10 | uniforme k=32 (control de especificidad: debe dar los MISMOS logits que k=10) | permutada k=1 y k=3 (dosis)
  salto_off (readout_skip a 0) | termino_atencion_off (readout_att a 0) | salto_off + uniforme k=10
Variables de entorno: MODO=piloto (filas de VALIDACION, punto de control ep8, pocos hilos, sin bootstrap) | MODO=final (100 000 filas de prueba, pesos.pt, bootstrap por dias).
SEMILLA (piloto), N_PILOTO, BOOT, HILOS. Salida: JSON en C:/tscmp/out/uso_atencion/.
"""
import sys, os, json, time, copy
sys.path.insert(0, 'C:/tscmp/src')
import numpy as np
import torch
import brazos as BZ
import tia1s_modelo as TM

MODO = os.environ.get('MODO', 'piloto')
HILOS = int(os.environ.get('HILOS', '3' if MODO == 'piloto' else '14'))
BOOT = int(os.environ.get('BOOT', '5000'))
SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]
DIRP = 'C:/tscmp/out/prueba'
OUT = 'C:/tscmp/out/uso_atencion'; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(HILOS)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])

dias_fn, cargar_fn = TM.fuente_datos('npz')
D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
X = np.ascontiguousarray(D['X'], dtype=np.float32)
S = TM.preparar_datos(D, T); del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr = np.flatnonzero(cand & np.isin(dd, tr_d))
mu, sd = TM.ajustar_escalado(X, f_tr, np.random.default_rng(int(P['semilla'])))
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)

if MODO == 'final':
    z = np.load('C:/tscmp/out/modelo1_test.npz'); filas, y, dia = z['fte'], z['yte'], z['dia']
    semillas = [s for s in SEEDS if os.path.exists(f'{DIRP}/A_s{s}/FIN.json')]
else:
    sem = int(os.environ.get('SEMILLA', SEEDS[0])); n = int(os.environ.get('N_PILOTO', '3000'))
    fv = np.load(f'{DIRP}/A_s{sem}/filas_validacion.npy'); filas = fv[np.random.default_rng(7).choice(len(fv), min(n, len(fv)), replace=False)]
    filas = np.sort(filas); y = S['Y'][filas, 0] if S['Y'].ndim > 1 else S['Y'][filas]; dia = dd[filas]; semillas = [sem]
log('modo', MODO, '| filas', len(filas), '| semillas', semillas)

CONDICIONES = [  # nombre: (intervencion, k, salto_off, termino_off)
    ('base', None, 0, False, False), ('uniforme_k10', 'uniforme', 10, False, False), ('permutada_k10', 'permutada', 10, False, False),
    ('uniforme_k32_control', 'uniforme', 32, False, False), ('permutada_k1', 'permutada', 1, False, False), ('permutada_k3', 'permutada', 3, False, False),
    ('salto_off', None, 0, True, False), ('termino_atencion_off', None, 0, False, True), ('salto_off_y_uniforme_k10', 'uniforme', 10, True, False)]


def cargar(sem):
    r = BZ.hacer_red('A', T)
    ruta = f'{DIRP}/A_s{sem}/' + ('pesos.pt' if MODO == 'final' else 'punto_ep8.pt')
    if MODO == 'piloto' and not os.path.exists(ruta): ruta = 'C:/datos_tslif/tia1s/modelo_1/pesos.pt'      # piloto: pesos de produccion (misma arquitectura), solo validacion
    r.load_state_dict(torch.load(ruta, map_location='cpu')); r.eval(); return r, ruta


def logits(red, inter, k, salto_off, term_off):
    r = copy.deepcopy(red)
    with torch.no_grad():
        if salto_off: r.readout_skip.weight.zero_()
        if term_off: r.readout_att.weight.zero_()
    r.attn.intervencion = inter; r.attn.filas_intervenidas = max(k, 1)
    p = TM.predecir(r, X, filas, T).astype(np.float64); p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def entropia(red, m=2048):
    r = copy.deepcopy(red); r.attn.guardar = True; r.attn.intervencion = None
    sub = filas[:m]; ents = []
    with torch.inference_mode():
        for a in range(0, len(sub), 512):
            r(TM.ventanas(X, sub[a:a + 512], T)); w = r.attn.a_guardada[:, :, -1, :].clamp_min(1e-12)       # ultima fila: atiende a las T posiciones permitidas
            ents.append((-(w * w.log()).sum(-1) / np.log(T)).mean(0).numpy())                                # entropia normalizada por cabeza (1 = uniforme)
    return np.mean(ents, 0).tolist()


dias_u, dpos = np.unique(dia, return_inverse=True); nd = len(dias_u)
def boot_dif(pa, pb, B, sem):
    ya = TM.preparar_auc(pa, y); yb = TM.preparar_auc(pb, y); rng = np.random.default_rng(sem); out = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd)[dpos]; out[i] = TM.auc_w(ya, w) - TM.auc_w(yb, w)
    return out

res = {'modo': MODO, 'n_filas': int(len(filas)), 'n_dias': int(nd), 'semillas': {}}
for sem in semillas:
    red, ruta = cargar(sem); t0 = time.time(); L = {}
    for nom, inter, k, so, to in CONDICIONES:
        L[nom] = logits(red, inter, k, so, to); log(f'[{sem}] {nom} listo ({time.time()-t0:.0f}s)')
    base = L['base']; auc0 = TM.auc(y, base); r = {'punto': ruta, 'auc_base': auc0, 'entropia_ultima_fila_por_cabeza': entropia(red), 'condiciones': {}}
    for nom, *_ in CONDICIONES[1:]:
        l = L[nom]; a = TM.auc(y, l); c = {'auc': a, 'dauc': a - auc0, 'cambio_logit_medio_abs': float(np.abs(l - base).mean()), 'cambio_de_signo': float(((l > 0) != (base > 0)).mean()),
                                         'max_dif_logit_vs_k10' if nom == 'uniforme_k32_control' else 'x': float(np.abs(l - L['uniforme_k10']).max()) if nom == 'uniforme_k32_control' else None}
        c.pop('x', None)
        if MODO == 'final':
            b = boot_dif(l.astype(np.float64), base, BOOT, 20261111); c['ic95_dauc_dias'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        r['condiciones'][nom] = c
    res['semillas'][str(sem)] = r
json.dump(res, open(f'{OUT}/uso_atencion_{MODO}.json', 'w', encoding='utf-8'), indent=1)
for s, r in res['semillas'].items():
    log('semilla', s, '| AUC base', round(r['auc_base'], 4), '| entropia', [round(e, 3) for e in r['entropia_ultima_fila_por_cabeza']])
    for nom, c in r['condiciones'].items(): log(f'   {nom:28s} dAUC {c["dauc"]:+.4f} | |dlogit| {c["cambio_logit_medio_abs"]:.4f} | signo {c["cambio_de_signo"]:.3f}' + (f' | max dif vs k10 {c["max_dif_logit_vs_k10"]:.2e}' if 'max_dif_logit_vs_k10' in c else ''))
