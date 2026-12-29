"""Paso 2 - Entrenar la red TS-LIF oficial con el MISMO regimen que la red con atencion (modelo 1) y predecir las MISMAS filas de prueba.

Uso: python paso2_entrenar_tslif.py --semilla 20261022 [--ventanas 24576] [--epocas 8] [--hilos 12] [--etiqueta humo]
Regimen identico a tia1s_modelo.entrenar_modelo: 146 dias, division 70/10/20 por dias, escalado con el entrenamiento, ventanas T=32, 24 576 ventanas por epoca,
lote 128, AdamW lr 1e-3 wd 1e-2, recorte de gradiente, paciencia 3, <= 8 epocas, presupuesto 30 min, seleccion por perdida de validacion (NUNCA por la prueba).
"""
import sys, os, json, time, argparse
sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor'); sys.path.insert(0, 'C:/tscmp/src')
import numpy as np
import torch
import torch.nn.functional as F
import tia1s_modelo as TM
import tialif_2h as T2
import tslif_baseline as B

ap = argparse.ArgumentParser()
ap.add_argument('--semilla', type=int, default=20261022)
ap.add_argument('--ventanas', type=int, default=24576)
ap.add_argument('--epocas', type=int, default=8)
ap.add_argument('--hilos', type=int, default=12)
ap.add_argument('--presupuesto_min', type=float, default=30.0)
ap.add_argument('--etiqueta', default='tslif')
ap.add_argument('--prueba', type=int, default=1, help='1 = predecir la prueba al terminar; 0 = solo entrenar (humo)')
a = ap.parse_args()

OUT = 'C:/tscmp/out'
M1 = 'C:/datos_tslif/tia1s/modelo_1'
cfg = json.load(open(M1 + '/config.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}
T = int(P['T']); sem = a.semilla
torch.set_num_threads(a.hilos)
t0 = time.time()
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)

dias_fn, cargar_fn = TM.fuente_datos('npz')
sel = TM.elegir_dias(dias_fn(), P['dias'])
D = cargar_fn(sel)
X = np.ascontiguousarray(D['X'], dtype=np.float32)
S = TM.preparar_datos(D, T)
del D
nd = len(S['nombres'])
tr_d, va_d, te_d, emb = TM.dividir_dias(nd, S['t_dia'])
cand = S['ok'] & S['lab']
dd = S['dcod']
f_tr, f_va, f_te = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d, te_d))
log(f'dias {len(sel)} | ventanas entreno {len(f_tr):,} validacion {len(f_va):,} prueba {len(f_te):,}')
rng0 = np.random.default_rng(int(P['semilla']))              # MISMO escalado/validacion que el modelo 1
mu, sd = TM.ajustar_escalado(X, f_tr, rng0)
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
Yt, Mt = torch.from_numpy(S['Y']), torch.from_numpy(S['M'])
fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))     # MISMAS 8192 filas de validacion que el modelo 1

rng = np.random.default_rng(sem + 11)
torch.manual_seed(sem)
red = B.RedTSLIFOficial(C=len(TM.RASGOS), T=T)
npar = sum(p.numel() for p in red.parameters())
n_pos = float(S['Y'][f_tr].sum())
wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
neurona = [p for n, p in red.named_parameters() if any(k in n for k in ('decay_factor', '.kk', '.yy', 'alpha_s', 'alpha_l'))]
ids = {id(p) for p in neurona}
resto = [p for p in red.parameters() if id(p) not in ids]
opt = torch.optim.AdamW([{'params': neurona, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR)
log(f'red TS-LIF oficial: {npar:,} parametros | semilla {sem} | hilos {a.hilos} | ventanas/epoca {a.ventanas} | epocas {a.epocas}')


def perdida(xb, yb, mb):
    logit = red.todo(xb)[0]
    Tn = logit.shape[1]
    w = torch.ones(Tn); w[-1] = T2.LAST_W; w = (w / w.mean())[None] * mb
    ce = lambda z: ((-(wp * yb * F.logsigmoid(z) + wn * (1 - yb) * F.logsigmoid(-z))) * w).sum() / w.sum().clamp(min=1e-8)
    p = torch.sigmoid(logit)
    ps = torch.sqrt(torch.clamp((p - p.mean()).pow(2).mean(), min=1e-12))
    return ce(logit) + T2.LPS * torch.relu(T2.MIN_PS - ps).pow(2)


E, L, pres = a.epocas, int(P['lote']), a.presupuesto_min * 60
nv = min(a.ventanas, len(f_tr))
off = np.arange(-T + 1, 1)[None, :]
mejor, est, sin, hist, ep_mejor = 1e9, None, 0, [], None
t_tr0 = time.time()
for ep in range(E):
    red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb, corte = 0.0, 0, False
    for j in range(0, nv, L):
        qb = q[j:j + L]; w_ = qb[:, None] + off
        opt.zero_grad()
        lo = perdida(TM.ventanas(X, qb, T), Yt[w_], Mt[w_])
        lo.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP)
        opt.step()
        Ls += float(lo.detach()) * len(qb); nb += len(qb)
        if (j // L) % 20 == 0:
            log(f'  ep {ep+1} {nb}/{nv} ventanas | loss {Ls/nb:.5f} | {nb/max(time.time()-t_e,1e-6):.0f} ventanas/s')
        if time.time() - t_tr0 > pres:
            corte = True; log('presupuesto agotado'); break
    lv, pv = TM.bce_val(red, X, fv, Yt, T)
    av = TM.auc(S['Y'][fv], pv)
    hist.append({'ep': ep + 1, 'loss_tr': Ls / max(nb, 1), 'loss_val': lv, 'auc_val': av, 'ventanas': nb, 's': round(time.time() - t_e, 1)})
    log(f"EPOCA {ep+1}/{E} loss_tr {Ls/max(nb,1):.5f} loss_val {lv:.5f} auc_val {av:.4f} {time.time()-t_e:.0f}s")
    if lv < mejor - 1e-5:
        mejor, est, sin, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0, ep + 1
    else:
        sin += 1
    if sin >= int(P['paciencia']): log('parada temprana'); break
    if corte or (ep + 1 < E and pres - (time.time() - t_tr0) < 0.8 * (time.time() - t_e)): log('sin tiempo para otra epoca'); break
t_entreno = time.time() - t_tr0
red.load_state_dict(est); red.eval()
tag = f'{a.etiqueta}_s{sem}'
torch.save(est, f'{OUT}/{tag}_pesos.pt')

# diagnostico de actividad neuronal (puerta): tasa de espigas por nodo sobre 2048 ventanas de VALIDACION
import copy
def medir_tasas(modo):
    r = copy.deepcopy(red); r.train(modo == 'entrenamiento') if modo == 'entrenamiento' else r.eval()
    B.NodoTSLIF.medir = True
    for m in r.modules():
        if isinstance(m, B.NodoTSLIF): m.tasas = []
    with torch.inference_mode():
        r(TM.ventanas(X, fv[:2048], T))
    out = r.tasas_de_espigas(); B.NodoTSLIF.medir = False
    return out
tasas_ent = medir_tasas('entrenamiento')
tasas = medir_tasas('evaluacion')
log('TASAS EN MODO ENTRENAMIENTO (BatchNorm con estadisticos del lote):')
for k, v in tasas_ent.items(): log(f"   {k:<18} soma {v['soma']:.4f}  dendrita {v['dendrita']:.4f}")
silenciosos = [k for k, v in tasas.items() if v['soma'] == 0.0]
log('TASAS EN MODO EVALUACION (el que se usa para predecir):')
for k, v in tasas.items(): log(f"   {k:<18} soma {v['soma']:.4f}  dendrita {v['dendrita']:.4f}")
log('nodos con soma en silencio (0 espigas):', silenciosos)

res = {'etiqueta': tag, 'semilla': sem, 'parametros': npar, 'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'loss_val_mejor': mejor,
       'auc_val_mejor': hist[ep_mejor - 1]['auc_val'], 'historial': hist, 'tiempo_entreno_s': round(t_entreno, 1), 'tasas_espigas': tasas,
       'nodos_silenciosos': silenciosos, 'tasas_espigas_modo_entrenamiento': tasas_ent, 'ventanas_por_epoca': nv, 'hilos': a.hilos}
if a.prueba:
    z = np.load(OUT + '/modelo1_test.npz')
    fte = z['fte']; yte = z['yte']
    t_p = time.time()
    p_ts = TM.predecir(red, X, fte, T)
    np.save(f'{OUT}/{tag}_ptest.npy', p_ts)
    res['auc_prueba'] = float(TM.auc(yte, p_ts)); res['auc_modelo1_misma_prueba'] = float(TM.auc(yte, z['p_tia']))
    log(f"AUC PRUEBA TS-LIF oficial: {res['auc_prueba']:.6f} | red con atencion (modelo 1): {res['auc_modelo1_misma_prueba']:.6f} | prediccion {time.time()-t_p:.0f}s")
res['tiempo_total_s'] = round(time.time() - t0, 1)
json.dump(res, open(f'{OUT}/{tag}_res.json', 'w', encoding='utf-8'), indent=1)
log('FIN paso 2', tag)
