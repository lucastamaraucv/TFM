"""TIA-LIF-MS (TIA-FIX = brazo F2) con DATOS REALES de BTC a 1 min con libro (pedido del usuario 2026-10-18 ≈ 22:40 UTC: «prueba TIA-LIF-MS con datos
reales de BTC»). Plan: plans/PREREG_TIALIFMS_REAL_BTC_1MIN.md. Mismo protocolo EXACTO que TIA en H-1MIN (h1min_tia.entrenar: rasgos F1, contexto 32 min
dentro del dia, division 60/20/20 por dias, 20 000 ventanas por epoca, max 8 epocas, paciencia 3, perdida enmascarada, lectura HIB descriptiva) y las
MISMAS semillas, para comparar en las mismas filas con la TIA original. NO modifica h1min_tia.py (congelado por H-1MIN).
Variantes:
  MS     = RedTIAFix(enc_ln=True) + AtencionFix(CFG['F2'])  (TIA-LIF-MS)
  MS_SIN = la MISMA red con la salida de la atencion a 0 y sin su lectura (como RedTIASinAtencion de H-1MIN; el codificador normalizado se conserva)
Diagnosticos en las filas de evaluacion (solo MS): perfil del peso de la atencion de la ULTIMA fila por retardo (0..31) y cabeza, y AUC con la
INTERVENCION causal (ultima fila uniforme / permutada; revisión r295).
Uso: python tiafix_real.py entrenar <D|C> <bloque> <semilla> <MS|MS_SIN> <salida.npz>
     python tiafix_real.py humo"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tialif_2h as T2
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import h1min_tia as HT
import tiafix_atencion as TA
import numpy as np, torch, torch.nn.functional as F
GUARDAR_EPOCAS = None   # r338 §6: prefijo de fichero; si no es None se guardan los pesos de cada época (<prefijo>_ep<k>.pt). No altera el entrenamiento.


class RedMSSinAtencion(TA.RedTIAFix):
    """RedTIAFix (codificador normalizado) con at = 0 y la = 0: lo unico distinto de MS."""
    def todo(self, x):
        B, T, C = x.shape
        s_in = torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)
        c0 = self.in_proj(s_in) + self.pe_scale * self.pos_enc[None, :T]
        if self.ln_enc is not None: c0 = self.ln_enc(c0)
        c_e = c0[..., None].expand(B, T, T2.DM, T2.TS)
        e_sd, e_ss, s0 = self.ts_embed(c_e)
        at = torch.zeros_like(s0)                                                                      # ABLACION: sin atencion
        pool = s0.mean(-1).mean(-1); m = torch.tril(torch.ones(T, T, dtype=x.dtype))
        g = 0.02 + 0.98 * torch.diagonal(torch.sigmoid(self.W_ta1(F.relu(self.W_ta0(pool[:, None, :] * m[None])))), dim1=1, dim2=2)
        z = s0 + at * g[..., None, None]
        c1 = T2.lineal_t(self.w1, z); _, _, f1 = self.ts_ff1(c1); c2 = T2.lineal_t(self.w2, f1); _, _, f2 = self.ts_ff2(c2)
        r_sd, r_ss, out = self.ts_res(f2 + z)
        oa = out.mean(-1); cs = torch.cumsum(oa, 1); cs0 = torch.cat([torch.zeros_like(cs[:, :T2.KR]), cs[:, :-T2.KR]], 1)
        ok = (cs - cs0) / torch.clamp(torch.arange(1, T + 1), max=T2.KR).view(1, -1, 1).to(x.dtype)
        aa = at.mean(-1); la = torch.zeros(B, T, dtype=x.dtype)                                        # ABLACION: sin lectura de la atencion
        logit = self.readout(self.drop(ok))[..., 0] + la + self.readout_skip(x)[..., 0]
        if self.diag is not None:
            dg = self.diag; dg.setdefault('embed_muertas', []).append(float((s0.amax((0, 1, 3)) == 0).float().mean()))
        cur = [c_e, s0, c1, c2, f2 + z]
        sch = [self.ts_embed.schur(), self.ts_ff1.schur(), self.ts_ff2.schur(), self.ts_res.schur()]
        return logit, la, torch.cat([ok[:, -1], aa[:, -1]], 1), cur, sch


def hacer_red(variante, C):
    if variante == 'MS':
        red = TA.RedTIAFix(C, T=HT.T_MIN, enc_ln=True); red.attn = TA.AtencionFix(TA.CFG['F2'], T=HT.T_MIN); return red
    if variante == 'MS_SIN': return RedMSSinAtencion(C, T=HT.T_MIN, enc_ln=True)
    raise ValueError(variante)


def entrenar(conjunto, bb, semilla, variante, salida, cual='F1'):
    """Copia LINEA A LINEA de h1min_tia.entrenar salvo (1) la red (hacer_red), (2) attn.proyectar() tras el paso (F2 usa la proyeccion) y (3) los
    diagnosticos de la atencion al final."""
    T2.TP.recursos.limitar(); torch.set_num_threads(1)
    G, Y, M, pos, bloque, y = HT.datos(conjunto, cual, bb); trf = np.flatnonzero(bloque < bb); evf = np.flatnonzero(bloque == bb)
    dtr = pos[trf] // 1440; ud = np.unique(dtr); n6, n8 = int(len(ud) * 0.6), int(len(ud) * 0.8)
    a, bv, cl = (pos[trf][np.isin(dtr, ud[i:j])] for i, j in ((0, n6), (n6, n8), (n8, len(ud)))); ev = pos[evf]
    g = np.random.default_rng(semilla); bv = np.sort(g.choice(bv, min(HT.N_VAL, len(bv)), replace=False)); clm = np.sort(g.choice(cl, min(HT.N_CL, len(cl)), replace=False))
    con_att = variante == 'MS'; torch.manual_seed(semilla); red = hacer_red(variante, G.shape[1])
    n_pos = float(Y[a].sum()); wn, wp = len(a) / (2.0 * (len(a) - n_pos)), len(a) / (2.0 * n_pos)
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR)
    Yt, Mt = torch.from_numpy(Y), torch.from_numpy(M); mejor, est, sin, hist = 1e9, None, 0, []
    pred = lambda idx, f='forward': torch.cat([getattr(red, f)(HT.ventanas_min(G, idx[j:j + 256])) for j in range(0, len(idx), 256)])
    for ep in range(HT.MAX_EP_MIN):
        red.train(); t0 = time.process_time(); q = g.choice(a, min(HT.VENTANAS, len(a)), replace=False); L = 0.0
        for j in range(0, len(q), T2.BATCH):
            qb = q[j:j + T2.BATCH]; w_ = np.stack([np.arange(p - HT.T_MIN + 1, p + 1) for p in qb])
            opt.zero_grad(); lo = HT.perdida_mascara(red, HT.ventanas_min(G, qb), Yt[w_], Mt[w_], wn, wp, con_att); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); L += float(lo) * len(qb)
            if con_att: red.attn.proyectar()                                                          # adenda r303: MS_SIN no usa su atencion (AtencionTIA, sin proyectar)
        red.eval()
        with torch.no_grad(): lv = float(F.binary_cross_entropy_with_logits(pred(bv), Yt[bv]))
        hist.append({'ep': ep, 'loss_tr': L / len(q), 'loss_val_ultima': lv, 'cpu_s': time.process_time() - t0})
        print(f'{conjunto} b{bb} {variante} semilla {semilla} ep {ep} loss_tr {L / len(q):.5f} loss_val {lv:.5f} {time.process_time() - t0:.0f}s RAM {T2.TP.recursos.ram_mb():.0f} MB', flush=True)
        T2.TP.recursos.vigilar(f'{variante} b{bb} ep {ep}')
        if GUARDAR_EPOCAS: torch.save({k: v.clone() for k, v in red.state_dict().items()}, f'{GUARDAR_EPOCAS}_ep{ep}.pt')
        if lv < mejor - 1e-5: mejor, est, sin = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0
        else:
            sin += 1
            if sin >= HT.PAC_MIN: break
    red.load_state_dict(est); red.eval(); extra = {}
    with torch.no_grad():
        pe = torch.sigmoid(pred(ev)).numpy(); Fc = pred(clm, 'rasgos').numpy(); red.diag = {}; Fe = pred(ev, 'rasgos').numpy()
        dg = {k: float(np.mean(v)) for k, v in red.diag.items()}; red.diag = None
        if con_att:                                                                                   # diagnosticos de la atencion en las filas de evaluacion
            at = red.attn; sub = ev[np.random.default_rng(semilla + 9).choice(len(ev), min(5000, len(ev)), replace=False)]
            A = []; at.guardar = True
            for j in range(0, len(sub), 256): red.forward(HT.ventanas_min(G, sub[j:j + 256])); A.append(at.a_guardada[:, :, -1, :].clone())
            at.guardar = False; A = torch.cat(A)                                                   # [N, H, T]; posicion T-1-k = retardo k
            extra['perfil_retardo'] = A.mean(0).flip(-1).numpy().round(4).tolist()               # [H][retardo 0..31]
            extra['peso_max_medio'] = float(A.max(-1).values.mean())
            for iv in ('uniforme', 'permutada'):
                at.intervencion = iv; extra[f'pe_{iv}'] = torch.sigmoid(pred(ev)).numpy(); at.intervencion = None
    ph, C = T2.V2.lectura_C(Fc, Y[clm].astype(int), Fe)
    np.savez(salida, ev_filas=evf, pe=pe, ph=ph, hist=json.dumps(hist), diag=json.dumps(dg), C_hib=C,
             **({'perfil_retardo': json.dumps(extra['perfil_retardo']), 'peso_max_medio': extra['peso_max_medio'], 'pe_uniforme': extra['pe_uniforme'],
                 'pe_permutada': extra['pe_permutada']} if con_att else {}))
    torch.save(est, os.path.splitext(salida)[0] + '_pesos.pt')                                       # adenda r300: pesos de la mejor epoca (si falla, el trabajo falla)
    a1, a2 = HT.auc_(y[evf], pe), HT.auc_(y[evf], ph)
    msg = f'FIN_MS {conjunto} b{bb} {variante} semilla {semilla} AUC red {a1:.5f} AUC HIB {a2:.5f} epocas {len(hist)}'
    if con_att: msg += f" | AUC uniforme {HT.auc_(y[evf], extra['pe_uniforme']):.5f} permutada {HT.auc_(y[evf], extra['pe_permutada']):.5f} peso max {extra['peso_max_medio']:.3f}"
    print(msg, flush=True)


def comprobar_pesos(conjunto, bb, variante, npz):
    """Adenda r300: los pesos guardados se cargan en una red NUEVA y reproducen las predicciones del npz en las filas de evaluacion."""
    G, Y, M, pos, bloque, y = HT.datos(conjunto, 'F1', bb); ev = pos[np.flatnonzero(bloque == bb)]
    red = hacer_red(variante, G.shape[1]); red.load_state_dict(torch.load(os.path.splitext(npz)[0] + '_pesos.pt')); red.eval()
    with torch.no_grad(): pe = torch.sigmoid(torch.cat([red(HT.ventanas_min(G, ev[j:j + 256])) for j in range(0, len(ev), 256)])).numpy()
    d = float(np.abs(pe - np.load(npz)['pe']).max()); assert d < 1e-6, f'los pesos guardados NO reproducen las predicciones: {d}'
    print('PESOS_OK', variante, 'diferencia maxima', d, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'entrenar':
        c, bb, s, v, out = sys.argv[2:7]; entrenar(c, int(bb), int(s), v, out)
    elif sys.argv[1] == 'humo':                                                                     # 1 epoca minima en D b1 para probar el camino completo
        HT.VENTANAS, HT.MAX_EP_MIN, HT.N_VAL, HT.N_CL = 640, 1, 256, 512
        for v in ('MS', 'MS_SIN'):
            f = f'{RAIZ}/logs_cloud/tiafix/real/humo_{v}.npz'; entrenar('D', 1, 20261101, v, f); comprobar_pesos('D', 1, v, f)
