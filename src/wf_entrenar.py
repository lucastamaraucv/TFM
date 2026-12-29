"""Walk-forward ligero: entrena UN brazo (A, S o Sp) en UN pliegue (F1 o F2) con la misma tuberia y reglas que entrenar_brazo.py (V2).
Cambia SOLO la particion por dias (ventana expansiva). F3 = corte actual de V2: no se reentrena (se reutiliza la red de la misma semilla).
Reanudable: guarda un punto de control por epoca (pesos, optimizador, estado aleatorio, historial, mejor BCE, paciencia) y lo retoma si el proceso se corta.
No evalua la prueba. Uso: python wf_entrenar.py <F1|F2> <A|S|Sp> <semilla> [hilos]"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import brazos as BZ
import numpy as np, torch
import tia1s_modelo as TM
import tialif_2h as T2
import h1min_tia as HT

PLIEGUES = {'F1': ((0, 43), (44, 58)), 'F2': ((0, 72), (73, 87))}   # (entrenamiento, validacion) en indices de dia; ver PREREG_WF.md
pl, brazo, sem = sys.argv[1], sys.argv[2], int(sys.argv[3]); hilos = int(sys.argv[4]) if len(sys.argv) > 4 else 14
MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4
OUT = f'C:/tscmp/out/wf/{pl}/{brazo}_s{sem}'; os.makedirs(OUT, exist_ok=True)
if os.path.exists(OUT + '/FIN.json'): print('ya terminado, se omite:', OUT); sys.exit(0)
torch.set_num_threads(hilos)
log = lambda *s: print(time.strftime('%H:%M:%S'), f'[{pl} {brazo} s{sem}]', *s, flush=True)
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}
T = int(P['T']); L = int(P['lote']); nv = int(P['ventanas']); t0 = time.time()
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
(a, b), (c, d) = PLIEGUES[pl]; tr_d, va_d = np.arange(a, b + 1), np.arange(c, d + 1)
cand = S['ok'] & S['lab']; dd = S['dcod']; f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d))
rng0 = np.random.default_rng(int(P['semilla']))                  # escalado y 8 192 filas de validacion FIJOS por pliegue (solo entrenamiento y validacion del pliegue)
mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
np.save(OUT + '/filas_validacion.npy', fv); np.savez(OUT + '/escalado.npz', mu=mu, sd=sd)
Yt, Mt = torch.from_numpy(S['Y']), torch.from_numpy(S['M'])
torch.manual_seed(sem); red = BZ.hacer_red(brazo, T); npar = BZ.parametros(red)
n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
din = [p for n, p in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR)
rng = np.random.default_rng(sem + 11)
off = np.arange(-T + 1, 1)[None, :]; mejor, est, ep_mejor, ref_mat, sin, hist, ep0 = 1e9, None, None, 1e9, 0, [], 0; motivo = 'tope'
CK = OUT + '/ckpt.pt'
if os.path.exists(CK):
    ck = torch.load(CK, map_location='cpu', weights_only=False)
    red.load_state_dict(ck['red']); opt.load_state_dict(ck['opt']); rng.bit_generator.state = ck['rng']
    mejor, est, ep_mejor, ref_mat, sin, hist, ep0 = ck['mejor'], ck['est'], ck['ep_mejor'], ck['ref_mat'], ck['sin'], ck['hist'], ck['ep']
    log(f'REANUDA desde la epoca {ep0}')
log(f'{pl} brazo {brazo}: {npar:,} parametros | semilla {sem} | entrenamiento {len(tr_d)} dias ({len(f_tr):,} filas) | validacion {len(va_d)} dias | hilos {hilos}')
t_tr0 = time.time()
for ep in range(ep0, TOPE):
    red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
    for j in range(0, nv, L):
        qb = q[j:j + L]; w_ = qb[:, None] + off; opt.zero_grad()
        lo = HT.perdida_mascara(red, TM.ventanas(X, qb, T), Yt[w_], Mt[w_], wn, wp, True); lo.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); red.attn.proyectar()
        Ls += float(lo.detach()) * len(qb); nb += len(qb)
    lv, pv = TM.bce_val(red, X, fv, Yt, T); av = TM.auc(S['Y'][fv], pv)
    hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - t_e, 1)})
    if lv < mejor: mejor, est, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
    if lv < ref_mat - MEJORA_MAT: ref_mat, sin = lv, 0
    else: sin += 1
    torch.save({'red': red.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'mejor': mejor, 'est': est, 'ep_mejor': ep_mejor, 'ref_mat': ref_mat, 'sin': sin, 'hist': hist, 'ep': ep + 1}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
    log(f"ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_mejor} ({mejor:.5f}) | sin mejora material {sin} | {time.time()-t_e:.0f}s")
    if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
torch.save(est, OUT + '/pesos.pt')
res = {'pliegue': pl, 'brazo': brazo, 'semilla': sem, 'parametros': npar, 'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'bce_val_mejor': mejor, 'auc_val_mejor': hist[ep_mejor - 1]['auc_val'],
       'motivo_parada': motivo, 'historial': hist, 'tiempo_total_s': round(time.time() - t0, 1), 'hilos': hilos, 'dias_entrenamiento': len(tr_d), 'dias_validacion': len(va_d),
       'reglas': {'min_epocas': MIN_EP, 'paciencia': PACIENCIA, 'tope': TOPE, 'mejora_material': MEJORA_MAT}}
json.dump(res, open(OUT + '/FIN.json', 'w', encoding='utf-8'), indent=1)
log(f"FIN | epocas {len(hist)} | mejor epoca {ep_mejor} | bce_val {mejor:.5f} | auc_val {res['auc_val_mejor']:.4f} | parada: {motivo}")
