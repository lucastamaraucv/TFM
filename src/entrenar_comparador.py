"""Entrena UN comparador (LSTM | DeepLOB) para una semilla con la MISMA tuberia que entrenar_brazo.py (A, S, Sp): mismo panel de 146 dias, mismas filas de validacion y de escalado,
mismo sorteo de ventanas por epoca (rng = semilla + 11), mismas reglas de parada (minimo 24 epocas, paciencia 10, mejora material 1e-4, tope 80) y checkpoint = BCE de validacion minima.
Diferencias declaradas: salida de UN logit por ventana (ultimo paso) y perdida BCE ponderada (wn, wp) solo en la ultima posicion; AdamW de la receta comun (sin grupos ni proyeccion de Schur). NO evalua la prueba.
Uso: python entrenar_comparador.py <LSTM|DeepLOB> <semilla> [hilos] [max_epocas_humo]   (con max_epocas_humo escribe en out/comparadores_humo, solo para medir tiempo)
"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud')
import numpy as np
import torch
import torch.nn.functional as F
import comparadores as CP
import tia1s_modelo as TM
import tialif_2h as T2

nombre, sem = sys.argv[1], int(sys.argv[2])
hilos = int(sys.argv[3]) if len(sys.argv) > 3 else 4
humo = int(sys.argv[4]) if len(sys.argv) > 4 else 0
MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, (humo if humo else 80), 1e-4
OUT = f'C:/tscmp/out/{"comparadores_humo" if humo else "comparadores"}/{nombre}_s{sem}'
os.makedirs(OUT, exist_ok=True)
if os.path.exists(OUT + '/FIN.json'):
    print('ya terminado, se omite:', OUT); sys.exit(0)
torch.set_num_threads(hilos)
log = lambda *s: print(time.strftime('%H:%M:%S'), f'[{nombre} s{sem}]', *s, flush=True)
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}
T = int(P['T']); L = int(P['lote']); nv = int(P['ventanas'])
t0 = time.time()

dias_fn, cargar_fn = TM.fuente_datos('npz')
sel = TM.elegir_dias(dias_fn(), P['dias'])
D = cargar_fn(sel)
X = np.ascontiguousarray(D['X'], dtype=np.float32)
S = TM.preparar_datos(D, T)
del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
cand = S['ok'] & S['lab']; dd = S['dcod']
f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d))
rng0 = np.random.default_rng(int(P['semilla']))                  # escalado y validacion FIJOS, iguales a los de A, S y Sp
mu, sd = TM.ajustar_escalado(X, f_tr, rng0)
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
Yt = torch.from_numpy(S['Y'])
np.save(OUT + '/filas_validacion.npy', fv)
ref = np.load('C:/tscmp/out/prueba/A_s20261022/filas_validacion.npy') if os.path.exists('C:/tscmp/out/prueba/A_s20261022/filas_validacion.npy') else None
if ref is not None: assert np.array_equal(ref, fv), 'las filas de validacion NO coinciden con las de A'

torch.manual_seed(sem)
red = CP.hacer_comparador(nombre)
npar = CP.parametros(red)
n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
opt = torch.optim.AdamW(red.parameters(), lr=T2.LR, weight_decay=T2.WD)
rng = np.random.default_rng(sem + 11)                            # mismo orden de ventanas que A, S y Sp con la misma semilla (diseno pareado)
log(f'{nombre}: {npar:,} parametros | semilla {sem} | hilos {hilos} | filas entrenamiento {len(f_tr):,}, validacion {len(fv):,} | min {MIN_EP}, paciencia {PACIENCIA}, tope {TOPE}')


def perdida(z, y):
    return (-(wp * y * F.logsigmoid(z) + wn * (1 - y) * F.logsigmoid(-z))).mean()


mejor, est, ep_mejor, ref_mat, sin, hist = 1e9, None, None, 1e9, 0, []
t_tr0 = time.time(); motivo = 'tope'
for ep in range(TOPE):
    red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
    for j in range(0, nv, L):
        qb = q[j:j + L]
        opt.zero_grad()
        lo = perdida(red(TM.ventanas(X, qb, T)), Yt[torch.from_numpy(qb)])
        lo.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step()
        Ls += float(lo.detach()) * len(qb); nb += len(qb)
    lv, pv = TM.bce_val(red, X, fv, Yt, T)
    av = TM.auc(S['Y'][fv], pv)
    hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - t_e, 1)})
    if lv < mejor:
        mejor, est, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
    if lv < ref_mat - MEJORA_MAT: ref_mat, sin = lv, 0
    else: sin += 1
    log(f"ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_mejor} ({mejor:.5f}) | sin mejora material {sin} | {time.time()-t_e:.0f}s")
    json.dump({'hist': hist, 'comparador': nombre, 'semilla': sem}, open(OUT + '/historial_parcial.json', 'w'), indent=1)
    if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
torch.save(est, OUT + '/pesos.pt')
res = {'comparador': nombre, 'semilla': sem, 'parametros': npar, 'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'bce_val_mejor': mejor,
       'auc_val_mejor': hist[ep_mejor - 1]['auc_val'], 'motivo_parada': motivo, 'estabilizado': motivo == 'paciencia', 'historial': hist,
       'tiempo_entreno_s': round(time.time() - t_tr0, 1), 'tiempo_total_s': round(time.time() - t0, 1), 'hilos': hilos, 'humo': bool(humo),
       'reglas': {'min_epocas': MIN_EP, 'paciencia': PACIENCIA, 'tope': TOPE, 'mejora_material': MEJORA_MAT}}
json.dump(res, open(OUT + '/FIN.json', 'w', encoding='utf-8'), indent=1)
log(f"FIN | epocas {len(hist)} | mejor epoca {ep_mejor} | bce_val {mejor:.5f} | auc_val {res['auc_val_mejor']:.4f} | parada: {motivo} | {res['tiempo_entreno_s']:.0f}s")
