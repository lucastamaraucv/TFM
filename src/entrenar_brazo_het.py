"""EXPLORATORIO (no forma parte de V2): copia de entrenar_brazo.py que usa brazos_het (brazo Sh = TS-LIF con neuronas heterogeneas por canal). Misma regla de parada, mismo escalado, misma validacion y mismo orden de ventanas que V2; no evalua la prueba.
Entrena UN brazo (A = TIA-LIF-MS, S = TS-LIF base, Sp = TS-LIF ampliada) para una semilla, con la tuberia del modelo 1 y las reglas del plan:
 - mismas 8 192 filas fijas de validacion (las del modelo 1), mismo escalado, misma division por dias, mismas ventanas de entrenamiento para igual semilla;
 - minimo 24 epocas antes de permitir parada, paciencia 10 (mejora material = BCE de validacion mejor en >= 1e-4 que en la ultima mejora material), tope 80 epocas;
 - seleccion del punto de control = BCE de validacion MINIMA exacta (empate: la primera);
 - NO se evalua la prueba aqui. Se guardan pesos del mejor punto y puntos de control de las epocas 8 y 24 (solo para describir la velocidad de aprendizaje).
Uso: python entrenar_brazo.py <A|S|Sp> <semilla> [hilos]
"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/src')
import brazos_het as BZ
import numpy as np
import torch
import torch.nn.functional as F
import tia1s_modelo as TM
import tialif_2h as T2
import h1min_tia as HT

brazo, sem = sys.argv[1], int(sys.argv[2])
hilos = int(sys.argv[3]) if len(sys.argv) > 3 else 8
MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4
OUT = f'C:/tscmp/out/exploratorio_het/{brazo}_s{sem}'
os.makedirs(OUT, exist_ok=True)
if os.path.exists(OUT + '/FIN.json'):
    print('ya terminado, se omite:', OUT); sys.exit(0)
torch.set_num_threads(hilos)
log = lambda *s: print(time.strftime('%H:%M:%S'), f'[{brazo} s{sem}]', *s, flush=True)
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
rng0 = np.random.default_rng(int(P['semilla']))                  # escalado y validacion FIJOS, iguales a los del modelo 1
mu, sd = TM.ajustar_escalado(X, f_tr, rng0)
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
Yt, Mt = torch.from_numpy(S['Y']), torch.from_numpy(S['M'])
np.save(OUT + '/filas_validacion.npy', fv)

torch.manual_seed(sem)
red = BZ.hacer_red(brazo, T, semilla=sem)
npar = BZ.parametros(red)
n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
din = [p for n, p in red.named_parameters() if n.split('.')[-1] in T2.DIN]
sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR)
rng = np.random.default_rng(sem + 11)                            # orden de ventanas: igual para A, S y Sp con la misma semilla (diseno pareado)
log(f'brazo {brazo}: {npar:,} parametros | semilla {sem} | hilos {hilos} | min {MIN_EP}, paciencia {PACIENCIA}, tope {TOPE} epocas')
off = np.arange(-T + 1, 1)[None, :]
mejor, est, ep_mejor, ref_mat, sin, hist = 1e9, None, None, 1e9, 0, []
t_tr0 = time.time(); motivo = 'tope'
for ep in range(TOPE):
    red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
    for j in range(0, nv, L):
        qb = q[j:j + L]; w_ = qb[:, None] + off
        opt.zero_grad()
        lo = HT.perdida_mascara(red, TM.ventanas(X, qb, T), Yt[w_], Mt[w_], wn, wp, True)
        lo.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); red.attn.proyectar()
        Ls += float(lo.detach()) * len(qb); nb += len(qb)
    lv, pv = TM.bce_val(red, X, fv, Yt, T)
    av = TM.auc(S['Y'][fv], pv)
    hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - t_e, 1)})
    if lv < mejor:                                                # minimo exacto (empate = la primera)
        mejor, est, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
    if lv < ref_mat - MEJORA_MAT: ref_mat, sin = lv, 0
    else: sin += 1
    if ep + 1 in (8, 24): torch.save({k: v.clone() for k, v in red.state_dict().items()}, f'{OUT}/punto_ep{ep+1}.pt')
    log(f"ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_mejor} ({mejor:.5f}) | sin mejora material {sin} | {time.time()-t_e:.0f}s")
    json.dump({'hist': hist, 'brazo': brazo, 'semilla': sem}, open(OUT + '/historial_parcial.json', 'w'), indent=1)
    if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
torch.save(est, OUT + '/pesos.pt')
res = {'brazo': brazo, 'semilla': sem, 'parametros': npar, 'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'bce_val_mejor': mejor,
       'auc_val_mejor': hist[ep_mejor - 1]['auc_val'], 'motivo_parada': motivo, 'estabilizado': motivo == 'paciencia', 'historial': hist,
       'tiempo_entreno_s': round(time.time() - t_tr0, 1), 'tiempo_total_s': round(time.time() - t0, 1), 'hilos': hilos,
       'reglas': {'min_epocas': MIN_EP, 'paciencia': PACIENCIA, 'tope': TOPE, 'mejora_material': MEJORA_MAT}}
json.dump(res, open(OUT + '/FIN.json', 'w', encoding='utf-8'), indent=1)
log(f"FIN | epocas {len(hist)} | mejor epoca {ep_mejor} | bce_val {mejor:.5f} | auc_val {res['auc_val_mejor']:.4f} | parada: {motivo} | {res['tiempo_entreno_s']:.0f}s")
