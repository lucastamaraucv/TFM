"""H-1MIN, C: TIA-LIF a 1 min con libro (plans/PREREG_CLOUD_H1MIN_INDICADORES_MODELOS_TIA.md §5) y su ablacion SIN ATENCION (revisión r288).
- Red: tialif_2h.RedTIA SIN CAMBIOS de arquitectura, con contexto T minutos dentro del mismo dia (rejilla completa de minutos; las ventanas nunca
  cruzan dias porque las filas empiezan en el minuto 60 > T - 1).
- Ablacion (revisión r288): la MISMA red con la salida de la atencion a 0 (z = s0) y sin la lectura de la atencion (la = 0); la compuerta g_t se conserva
  en el codigo (con at = 0 no actua). Misma semilla, mismas ventanas y mismo regimen.
- Perdida: la de TIALIF-2H (tialif_2h.perdida) con la entropia cruzada ENMASCARADA en las posiciones del contexto sin etiqueta (minutos con cambio 0
  o sin datos): en la rejilla de minutos no todas las posiciones tienen etiqueta.
Uso: python h1min_tia.py tiempo"""
import json, math, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tialif_2h as T2                                                                    # importa recursos antes que numpy (via tslif_puro)
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import numpy as np, torch, torch.nn.functional as F

T_MIN = 32


class RedTIASinAtencion(T2.RedTIA):
    """Copia de RedTIA.todo con at = 0 y la = 0 (lo unico distinto)."""
    def todo(self, x):
        B, T, C = x.shape
        s_in = torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)
        c_e = (self.in_proj(s_in) + self.pe_scale * self.pos_enc[None, :T])[..., None].expand(B, T, T2.DM, T2.TS)
        e_sd, e_ss, s0 = self.ts_embed(c_e)
        at = torch.zeros_like(s0); cur_a, sch_a = [], []                                               # ABLACION: sin atencion
        pool = s0.mean(-1).mean(-1); m = torch.tril(torch.ones(T, T, dtype=x.dtype))
        g = 0.02 + 0.98 * torch.diagonal(torch.sigmoid(self.W_ta1(F.relu(self.W_ta0(pool[:, None, :] * m[None])))), dim1=1, dim2=2)
        z = s0 + at * g[..., None, None]
        c1 = T2.lineal_t(self.w1, z); _, _, f1 = self.ts_ff1(c1); c2 = T2.lineal_t(self.w2, f1); _, _, f2 = self.ts_ff2(c2)
        r_sd, r_ss, out = self.ts_res(f2 + z)
        oa = out.mean(-1); cs = torch.cumsum(oa, 1); cs0 = torch.cat([torch.zeros_like(cs[:, :T2.KR]), cs[:, :-T2.KR]], 1)
        ok = (cs - cs0) / torch.clamp(torch.arange(1, T + 1), max=T2.KR).view(1, -1, 1).to(x.dtype)
        aa = at.mean(-1); la = torch.zeros(B, T, dtype=x.dtype)                                        # ABLACION: sin lectura de la atencion
        logit = self.readout(self.drop(ok))[..., 0] + la + self.readout_skip(x)[..., 0]
        cur = [c_e, s0, c1, c2, f2 + z]
        sch = [self.ts_embed.schur(), self.ts_ff1.schur(), self.ts_ff2.schur(), self.ts_res.schur()]
        return logit, la, torch.cat([ok[:, -1], aa[:, -1]], 1), cur, sch


def perdida_mascara(red, xb, yb, mb, wn, wp, con_atencion=True):
    """tialif_2h.perdida con la entropia cruzada solo en las posiciones con etiqueta (mb = 1)."""
    logit, la, _, cur, sch = red.todo(xb); T = logit.shape[1]
    w = torch.ones(T); w[-1] = T2.LAST_W; w = (w / w.mean())[None] * mb
    ce = lambda z: ((-(wp * yb * F.logsigmoid(z) + wn * (1 - yb) * F.logsigmoid(-z))) * w).sum() / w.sum().clamp(min=1e-8)
    p = torch.sigmoid(logit); ps = torch.sqrt(torch.clamp((p - p.mean()).pow(2).mean(), min=1e-12))
    l_stab = torch.stack([v.pow(2).sum() for v in sch]).sum(); l_cur = torch.stack([torch.relu(c.abs() - T2.CMAX).pow(2).sum() for c in cur]).sum()
    l_att = T2.L_ATT * ce(la) if con_atencion else 0.0
    return ce(logit) + l_att + T2.L2 * l_stab + T2.L3 * l_cur + T2.LPS * torch.relu(T2.MIN_PS - ps).pow(2)


VENTANAS, MAX_EP_MIN, PAC_MIN, N_VAL, N_CL = 20000, 8, 3, 5000, 10000
SEMILLAS_MIN = (20261101, 20262101, 20263101)


def datos(conjunto, cual, bb):
    """Rejilla global (dias x 1440 minutos) de F (estandarizado con el entrenamiento del bloque; NaN -> 0), etiqueta y mascara por minuto."""
    import pandas as pd
    from h1min_panel import dias
    from h1min_e20 import rejilla_dia
    DIRM = RAIZ + '/logs_cloud/h1min'
    P = dict(np.load(os.path.join(DIRM, f'panel_{conjunto}.npz'))); R = dias(conjunto); nd = len(R)
    zi = np.load(os.path.join(DIRM, 'ind62_1m.npz')); ti, I = zi['t'], zi['X']
    m = np.array(json.load(open(os.path.join(DIRM, 'GA_real.json')))['mascara'], bool) if cual == 'F1' else np.zeros(62, bool); ci = np.flatnonzero(m)
    F = np.hstack([P['X'], P['I'][:, m]]).astype(np.float64); tr = np.flatnonzero(P['bloque'] < bb); mu = np.nanmean(F[tr], 0); sd = np.nanstd(F[tr], 0) + 1e-12
    t0 = [int(pd.Timestamp(str(R[j]['dia']), tz='UTC').value // 10 ** 6) for j in range(nd)]
    G = np.zeros((nd * 1440, F.shape[1]), np.float32)
    for j in range(nd):
        g, _ = rejilla_dia(R[j], None, ci, I, ti, t0[j]); G[j * 1440:(j + 1) * 1440] = np.nan_to_num((g - mu) / sd, nan=0.0)
    pos = P['dia'].astype(np.int64) * 1440 + P['minuto'].astype(np.int64)
    Y = np.zeros(nd * 1440, np.float32); M = np.zeros(nd * 1440, np.float32); Y[pos] = P['y']; M[pos] = 1.0
    return G, Y, M, pos, P['bloque'], P['y'].astype(int)


def ventanas_min(G, idx, T=T_MIN):
    return torch.from_numpy(np.stack([G[p - T + 1:p + 1] for p in idx]))


def entrenar(conjunto, cual, bb, semilla, variante, salida):
    """Regimen V2 de TIALIF-2H adaptado (pre-registro §5, §10.4, revisión r290): division 60/20/20 por DIAS de entrenamiento, 20 000 ventanas al azar
    por epoca, parada temprana por la BCE de la ultima posicion en 5000 filas fijas (semilla) de los dias de validacion, max 8 epocas, paciencia 3."""
    T2.TP.recursos.limitar(); torch.set_num_threads(1)
    G, Y, M, pos, bloque, y = datos(conjunto, cual, bb); trf = np.flatnonzero(bloque < bb); evf = np.flatnonzero(bloque == bb)
    # revisión r290: division 60/20/20 por DIAS completos (tramos temporales contiguos). Las ventanas no cruzan dias, asi que la purga del contexto
    # (32 min) y del horizonte de la etiqueta (1 min) es automatica entre ajuste, validacion y lectura
    dtr = pos[trf] // 1440; ud = np.unique(dtr); n6, n8 = int(len(ud) * 0.6), int(len(ud) * 0.8)
    a, bv, cl = (pos[trf][np.isin(dtr, ud[i:j])] for i, j in ((0, n6), (n6, n8), (n8, len(ud)))); ev = pos[evf]
    g = np.random.default_rng(semilla); bv = np.sort(g.choice(bv, min(N_VAL, len(bv)), replace=False)); clm = np.sort(g.choice(cl, min(N_CL, len(cl)), replace=False))
    con_att = variante == 'ATT'; torch.manual_seed(semilla); red = (T2.RedTIA if con_att else RedTIASinAtencion)(G.shape[1], T=T_MIN)
    n_pos = float(Y[a].sum()); wn, wp = len(a) / (2.0 * (len(a) - n_pos)), len(a) / (2.0 * n_pos)
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR)
    Yt, Mt = torch.from_numpy(Y), torch.from_numpy(M); mejor, est, sin, hist = 1e9, None, 0, []
    pred = lambda idx, f='forward': torch.cat([getattr(red, f)(ventanas_min(G, idx[j:j + 256])) for j in range(0, len(idx), 256)])
    for ep in range(MAX_EP_MIN):
        red.train(); t0 = time.process_time(); q = g.choice(a, min(VENTANAS, len(a)), replace=False); L = 0.0
        for j in range(0, len(q), T2.BATCH):
            qb = q[j:j + T2.BATCH]; w_ = np.stack([np.arange(p - T_MIN + 1, p + 1) for p in qb])
            opt.zero_grad(); lo = perdida_mascara(red, ventanas_min(G, qb), Yt[w_], Mt[w_], wn, wp, con_att); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); L += float(lo) * len(qb)
        red.eval()
        with torch.no_grad(): lv = float(F.binary_cross_entropy_with_logits(pred(bv), Yt[bv]))
        hist.append({'ep': ep, 'loss_tr': L / len(q), 'loss_val_ultima': lv, 'cpu_s': time.process_time() - t0})
        print(f'{conjunto} {cual} b{bb} {variante} semilla {semilla} ep {ep} loss_tr {L / len(q):.5f} loss_val {lv:.5f} {time.process_time() - t0:.0f}s RAM {T2.TP.recursos.ram_mb():.0f} MB', flush=True)
        T2.TP.recursos.vigilar(f'{variante} b{bb} ep {ep}')
        if lv < mejor - 1e-5: mejor, est, sin = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0
        else:
            sin += 1
            if sin >= PAC_MIN: break
    red.load_state_dict(est); red.eval()
    with torch.no_grad():
        pe = torch.sigmoid(pred(ev)).numpy(); Fc = pred(clm, 'rasgos').numpy(); red.diag = {}; Fe = pred(ev, 'rasgos').numpy()
        dg = {k: float(np.mean(v)) for k, v in red.diag.items()}; red.diag = None
    ph, C = T2.V2.lectura_C(Fc, Y[clm].astype(int), Fe)
    rpb = red.attn.rpb.detach().numpy().round(4).tolist() if con_att else None                     # sesgo de POSICION aprendido por cabeza (diagnostico P6)
    np.savez(salida, ev_filas=evf, pe=pe, ph=ph, hist=json.dumps(hist), diag=json.dumps(dg), rpb=json.dumps(rpb), C_hib=C)
    a1, a2 = auc_(y[evf], pe), auc_(y[evf], ph)
    print(f'FIN_TIA {conjunto} {cual} b{bb} {variante} semilla {semilla} AUC red {a1:.5f} AUC HIB {a2:.5f} epocas {len(hist)}', flush=True)


def auc_(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def tiempo():
    T2.TP.recursos.limitar(); torch.set_num_threads(1); torch.manual_seed(0)
    C = 21; B = T2.BATCH
    for nom, cls, att in (('ATT', T2.RedTIA, True), ('SIN_ATT', RedTIASinAtencion, False)):
        red = cls(C, T=T_MIN); opt = torch.optim.AdamW(red.parameters(), lr=T2.LR)
        xb = torch.randn(B, T_MIN, C); yb = (torch.rand(B, T_MIN) > 0.5).float(); mb = (torch.rand(B, T_MIN) > 0.45).float(); mb[:, -1] = 1
        t0 = time.process_time(); n = 6
        for _ in range(n):
            opt.zero_grad(); lo = perdida_mascara(red, xb, yb, mb, 1.0, 1.0, att); lo.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step()
        s = (time.process_time() - t0) / n
        print(f'{nom}: {s:.2f} s por lote de {B} | 20 000 ventanas = {20000 / B * s / 60:.1f} min por epoca', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'tiempo': tiempo()
    elif sys.argv[1] == 'entrenar':                                                              # entrenar <D|C> <F0|F1> <bloque> <semilla> <ATT|SIN_ATT> <salida.npz>
        c, f_, bb, s, v, out = sys.argv[2:8]
        if not os.path.exists(out): entrenar(c, f_, int(bb), int(s), v, out)
    elif sys.argv[1] == 'humo':                                                                  # 1 epoca minima en D b1 para probar el camino completo
        VENTANAS, MAX_EP_MIN, N_VAL, N_CL = 640, 1, 256, 512
        entrenar('D', 'F0', 1, 1, 'ATT', RAIZ + '/logs_cloud/h1min/tia_humo_att.npz'); entrenar('D', 'F0', 1, 1, 'SIN_ATT', RAIZ + '/logs_cloud/h1min/tia_humo_sin.npz')
