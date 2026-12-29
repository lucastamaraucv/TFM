"""TSLIF-DH2 (plans/PREREG_CLOUD_TSLIF_DH2_ETH.md): TS-LIF + DH-LIF FIEL con el regimen de entrenamiento de V2, en una unidad NUNCA usada por las
variantes TS-LIF (ETH a 2 h, 4 bloques de la comparativa H-M), con V2 como control pareado (revisión r168).
Arquitecturas:
  V2  : tslif_v2.RedV2 sin cambios (control).
  DH2 : capa recurrente con D = 4 ramas dendriticas por neurona (como tslif_dh: reparto de entradas sin solapamiento) con DOS cambios de DH-LIF
        (Zheng et al., Nat. Commun. 2024; teorias_resumenes/Temporal dendritic heterogeneity...md):
        (1) ramas SIN reinicio (ec. 5 y secs. 10.1 y 11): v_{d,b} = a1_{b,n} v_{d,b} + b1 v_s + (1 - a1_{b,n}) c_b   (tslif_dh restaba g1 * s_d);
        (2) heterogeneidad POR NEURONA: tau_{b,n} log-uniforme en la banda b de [1, 96] micro-pasos (bordes 96^(b/4)), a1 = exp(-1/tau)
            (tslif_dh usaba los mismos 4 tau para las 128 neuronas).
        La espiga dendritica s_d = H(v_d - 1) se conserva como salida TS-LIF (s_mix = k s_d + (1 - k) s_s), sin reinicio; soma TS-LIF sin cambios.
Entrenamiento = tslif_v2.entrenar (division anidada 60/20/20, AdamW wd 1e-2 + dropout 0,1, 3 semillas, parada temprana, lectura con la regla de C),
con 'a1r' (alfa de las ramas) en el grupo de la dinamica (lr 5e-3, sin weight decay).
Uso: python tslif_dh2.py <dir_salida> <moneda> <V2|DH2|V2BN|DH2BN> [bloques=0,1,2,3] [humo]
     python tslif_dh2.py control                 (controles previos: entradas('BTC') = tslif_puro.entradas(); entrenar V2 = tslif_v2.entrenar en humo)"""
import json, math, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tslif_puro as TP                                                                   # importa recursos antes que numpy
import tslif_v2 as V2
import numpy as np, torch, torch.nn as nn

D_RAMAS, TAU_MAX, SEM_TAU, SEM_MASCARA = 4, 96.0, 20261205, 20261203
DIN = ('a1', 'a2', 'b1', 'b2', 'g1', 'g2', 'k', 'a1r')                                    # grupo de la dinamica (V2 + alfa de las ramas)


def entradas(nombre):
    """Igual que tslif_puro.entradas, para cualquier serie de hm_ranking_modelos.series() (escalado con las filas anteriores al primer bloque)."""
    import hm_ranking_modelos as H
    from indicadores62 import escalar
    from e20e22_canales import canales
    for nom, r, I62, bloques, n_esc, *_ in H.series():
        if nom == nombre: break
    else: raise KeyError(nombre)
    i = np.arange(len(r)); esc = float(np.std(r[1:n_esc])); cb = 2.0 * np.tanh(r / esc / 2.0)
    X = np.hstack([escalar(I62, i < n_esc), canales(r, [5, 22, 60]), cb[:, None]]).astype(np.float32); X = np.nan_to_num(X)
    yd = np.zeros(len(r), np.float32); yd[:-1] = (r[1:] > 0); return X, yd, [int(b) for b in bloques]


class RedDH2(V2.RedV2):
    def __init__(self, C, H=TP.H_OC, D=D_RAMAS):
        super().__init__(C); self.D = D; n_in = C + H
        del self.win, self.wrec
        self.wb = nn.Linear(n_in, D * H)                                                    # corrientes de las D ramas
        g = torch.Generator().manual_seed(SEM_MASCARA); grupo = torch.randperm(n_in, generator=g) % D   # = tslif_dh: entradas sin solapamiento entre ramas
        mask = torch.zeros(D, n_in); mask[grupo, torch.arange(n_in)] = 1.0
        self.register_buffer('mascara', mask.repeat_interleave(H, 0))                       # (D*H, n_in)
        bo = torch.linspace(0.0, math.log(TAU_MAX), D + 1)                                  # bandas de log tau: [0, log96/4), ..., [3 log96/4, log96]
        u = torch.rand(D, H, generator=torch.Generator().manual_seed(SEM_TAU))
        tau = torch.exp(bo[:-1, None] + u * (bo[1:] - bo[:-1])[:, None]); a1 = torch.exp(-1.0 / tau).clamp(1e-4, 1 - 1e-4)
        self.a1r = nn.Parameter(torch.log(a1 / (1 - a1)))                                   # (D, H): heterogeneo entre ramas Y entre neuronas
        self.register_buffer('a1_inicio', a1.clone()); self.diag = None
    def rasgos(self, X):
        B, T, C = X.shape; x = nn.functional.pad(X.transpose(1, 2), (2, 0))
        cur = self.bn(self.conv(x)).view(B, C, self.Ts, T).permute(3, 2, 0, 1).reshape(T * self.Ts, B, C)
        S, _ = self.enc(cur)
        _, a2, b1, b2, _, g2, k = self.rec.coef(); H = a2.shape[0]; D = self.D; a1 = torch.sigmoid(self.a1r)   # g1 ya no se usa (sin reinicio)
        W = self.wb.weight * self.mascara
        vdb = X.new_zeros(B, D, H); vs = sd = ss = smix = acc = X.new_zeros(B, H); sd_ult = X.new_zeros(B, H)
        for t in range(T * self.Ts):
            cb = nn.functional.linear(torch.cat([S[t], smix], 1), W, self.wb.bias).view(B, D, H)
            vdb = a1 * vdb + b1 * vs[:, None, :] + (1 - a1) * cb                              # DH-LIF ec. 5: la rama NO se reinicia
            vd = vdb.mean(1); sd = TP.Espiga.apply(vd - 1.0)
            vs = a2 * vs + b2 * vd + (1 - a2) * cb.sum(1) - g2 * ss; ss = TP.Espiga.apply(vs - 1.0); smix = k * sd + (1 - k) * ss
            if t >= (T - 1) * self.Ts: acc = acc + smix / self.Ts; sd_ult = sd_ult + sd / self.Ts
        if self.diag is not None:                                                              # controles descriptivos preregistrados (r168)
            self.diag['tasa_sd'].append(float(sd_ult.mean())); self.diag['tasa_ss'].append(float((acc - k * sd_ult).div(1 - k).mean()))
            self.diag['frac_sd_saturada'].append(float((sd_ult == 1).float().mean())); self.diag['frac_sd_muerta'].append(float((sd_ult == 0).float().mean()))
            self.diag['vd_abs_p99'].append(float(torch.quantile(vdb.abs().flatten()[:200000], 0.99)))
        return torch.cat([acc, vs], 1)


class RedV2BN(V2.RedV2):
    """V2 con BN sobre la corriente de entrada de la capa recurrente («Linear -> BN -> TS-LIF», Fig. 8b del articulo TS-LIF): c = BN(W_in S) + W_rec s_mix.
    La BN normaliza a la vez todos los micro-pasos y el lote (como la BN del codificador). Solo se usa si la regla del pre-registro lo indica."""
    def __init__(self, C):
        super().__init__(C); self.bnrec = nn.BatchNorm1d(self.win.out_features)
    def rasgos(self, X):
        B, T, C = X.shape; x = nn.functional.pad(X.transpose(1, 2), (2, 0))
        cur = self.bn(self.conv(x)).view(B, C, self.Ts, T).permute(3, 2, 0, 1).reshape(T * self.Ts, B, C)
        S, _ = self.enc(cur)
        a1, a2, b1, b2, g1, g2, k = self.rec.coef(); H = self.win.out_features; P = S.shape[0]
        ff = self.bnrec(self.win(S).reshape(P * B, H)).view(P, B, H)
        vd = vs = sd = ss = smix = acc = X.new_zeros(B, H)
        for t in range(P):
            c = ff[t] + self.wrec(smix)
            vd = a1 * vd + b1 * vs + (1 - a1) * c - g1 * sd; vs = a2 * vs + b2 * vd + (1 - a2) * c - g2 * ss
            sd = TP.Espiga.apply(vd - 1.0); ss = TP.Espiga.apply(vs - 1.0); smix = k * sd + (1 - k) * ss
            if t >= (T - 1) * self.Ts: acc = acc + smix / self.Ts
        return torch.cat([acc, vs], 1)


class RedDH2BN(RedDH2):
    """DH2 con BN sobre la parte de entrada (S) de la corriente de CADA rama: c_b = BN(W_{b,S} S) + W_{b,R} s_mix (misma mascara que DH2)."""
    def __init__(self, C, H=TP.H_OC, D=D_RAMAS):
        super().__init__(C, H, D); self.bnrec = nn.BatchNorm1d(D * H)
    def rasgos(self, X):
        B, T, C = X.shape; x = nn.functional.pad(X.transpose(1, 2), (2, 0))
        cur = self.bn(self.conv(x)).view(B, C, self.Ts, T).permute(3, 2, 0, 1).reshape(T * self.Ts, B, C)
        S, _ = self.enc(cur)
        _, a2, b1, b2, _, g2, k = self.rec.coef(); H = a2.shape[0]; D = self.D; a1 = torch.sigmoid(self.a1r); P = S.shape[0]
        W = self.wb.weight * self.mascara; WS, WR = W[:, :C], W[:, C:]
        ff = self.bnrec(nn.functional.linear(S, WS, self.wb.bias).reshape(P * B, D * H)).view(P, B, D * H)
        vdb = X.new_zeros(B, D, H); vs = sd = ss = smix = acc = X.new_zeros(B, H); sd_ult = X.new_zeros(B, H)
        for t in range(P):
            cb = (ff[t] + nn.functional.linear(smix, WR)).view(B, D, H)
            vdb = a1 * vdb + b1 * vs[:, None, :] + (1 - a1) * cb                              # DH-LIF ec. 5: la rama NO se reinicia
            vd = vdb.mean(1); sd = TP.Espiga.apply(vd - 1.0)
            vs = a2 * vs + b2 * vd + (1 - a2) * cb.sum(1) - g2 * ss; ss = TP.Espiga.apply(vs - 1.0); smix = k * sd + (1 - k) * ss
            if t >= (T - 1) * self.Ts: acc = acc + smix / self.Ts; sd_ult = sd_ult + sd / self.Ts
        if self.diag is not None:
            self.diag['tasa_sd'].append(float(sd_ult.mean())); self.diag['tasa_ss'].append(float((acc - k * sd_ult).div(1 - k).mean()))
            self.diag['frac_sd_saturada'].append(float((sd_ult == 1).float().mean())); self.diag['frac_sd_muerta'].append(float((sd_ult == 0).float().mean()))
            self.diag['vd_abs_p99'].append(float(torch.quantile(vdb.abs().flatten()[:200000], 0.99)))
        return torch.cat([acc, vs], 1)


ARQ = {'V2': V2.RedV2, 'DH2': RedDH2, 'V2BN': RedV2BN, 'DH2BN': RedDH2BN}


def coef_dh2(red):
    a1 = torch.sigmoid(red.a1r).detach().numpy().astype(float); a0 = red.a1_inicio.numpy().astype(float); d = np.abs(a1 - a0)
    return {'alfa1_por_rama_p50': np.median(a1, 1).tolist(), 'alfa1_por_rama_min': a1.min(1).tolist(), 'alfa1_por_rama_max': a1.max(1).tolist(),
            'alfa1_inicio_por_rama_p50': np.median(a0, 1).tolist(), 'dif_abs_alfa1_p50': float(np.median(d)), 'dif_abs_alfa1_max': float(d.max()),
            'frac_alfa1_movidos_mas_de_0.01': float((d > 0.01).mean())}


def entrenar(Red, X, yd, s, semilla, humo=False, devolver_red=False):
    """Copia de tslif_v2.entrenar con la clase de red como argumento y 'a1r' en el grupo de la dinamica (con Red = RedV2 es identica a V2)."""
    tr = np.arange(TP.T_CTX, s - 1); n6, n8 = int(len(tr) * 0.6), int(len(tr) * 0.8)
    a, b, cl = tr[:n6], tr[n6:n8], tr[n8:]; ev = np.arange(s, s + TP.LB)
    if humo: a, b, cl, ev = a[-640:], b[-256:], cl[-512:], ev[:256]
    torch.manual_seed(semilla); red = Red(X.shape[1])
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in DIN]; ids = {id(p) for p in din}
    resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din, 'lr': V2.LR_DIN, 'weight_decay': 0.0}, {'params': resto, 'lr': TP.LR, 'weight_decay': V2.WD}])
    lossf = nn.BCEWithLogitsLoss(); g = np.random.default_rng(semilla); mejor, est, sin, hist = 1e9, None, 0, []
    for ep in range(1 if humo else TP.MAX_EP):
        red.train(); t0 = time.process_time(); perm = g.permutation(a); L = 0.0
        for j in range(0, len(perm), TP.BATCH):
            q = perm[j:j + TP.BATCH]; opt.zero_grad(); lo = lossf(red(TP.ventanas(X, q)), torch.from_numpy(yd[q])); lo.backward(); opt.step(); L += float(lo) * len(q)
        red.eval()
        with torch.no_grad(): pv = torch.cat([red(TP.ventanas(X, b[j:j + 256])) for j in range(0, len(b), 256)])
        lv = float(lossf(pv, torch.from_numpy(yd[b]))); hist.append({'ep': ep, 'loss_tr': L / len(a), 'loss_val': lv, 'cpu_s': time.process_time() - t0})
        print(f'bloque {s} semilla {semilla} ep {ep} loss_tr {L / len(a):.5f} loss_val {lv:.5f} {time.process_time() - t0:.0f}s RAM {TP.recursos.ram_mb():.0f} MB', flush=True)
        TP.recursos.vigilar(f'bloque {s}')
        if lv < mejor - 1e-5: mejor, est, sin = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0
        else:
            sin += 1
            if sin >= TP.PACIENCIA: break
    red.load_state_dict(est); red.eval()
    with torch.no_grad():
        pe = torch.sigmoid(torch.cat([red(TP.ventanas(X, ev[j:j + 256])) for j in range(0, len(ev), 256)])).numpy()
        Fc = torch.cat([red.rasgos(TP.ventanas(X, cl[j:j + 256])) for j in range(0, len(cl), 256)]).numpy()
        if isinstance(red, RedDH2): red.diag = {'tasa_sd': [], 'tasa_ss': [], 'frac_sd_saturada': [], 'frac_sd_muerta': [], 'vd_abs_p99': []}
        Fe = torch.cat([red.rasgos(TP.ventanas(X, ev[j:j + 256])) for j in range(0, len(ev), 256)]).numpy()
    a1 = torch.sigmoid(red.rec.a1).detach().numpy()
    coef = {'alfa1_p50': float(np.median(a1)), 'alfa1_min': float(a1.min()), 'alfa1_max': float(a1.max()), 'kappa_p50': float(np.median(torch.sigmoid(red.rec.k).detach().numpy()))}
    if isinstance(red, RedDH2): coef = {'ramas': coef_dh2(red), 'diag_eval': {k: float(np.mean(v)) for k, v in red.diag.items()}, 'kappa_p50': coef['kappa_p50']}
    return (pe, ev, cl, Fc, Fe, hist, coef) + ((red,) if devolver_red else ())


def main(salida, moneda, arq, bloques='0,1,2,3', humo=None):
    TP.recursos.limitar(); os.makedirs(salida, exist_ok=True); Red = ARQ[arq]
    X, yd, Bq = entradas(moneda)
    for jb in [int(x) for x in bloques.split(',')]:
        s = Bq[jb]; f = os.path.join(salida, f'tslif_{arq}_{moneda}_b{jb}.npz')
        if os.path.exists(f) and not humo: print('ya existe', f, flush=True); continue
        PE, PH, meta = [], [], []
        for j in range(V2.SEMILLAS if not humo else 1):
            sem = 20261201 + s + 1000 * j; pe, ev, cl, Fc, Fe, hist, coef = entrenar(Red, X, yd, s, sem, humo=bool(humo))
            ph, C = V2.lectura_C(Fc, yd[cl], Fe); PE.append(pe); PH.append(ph); meta.append({'semilla': sem, 'historial': hist, 'coef': coef, 'C_hib': C})
            print(f'{moneda} {arq} b{jb} semilla {sem} AUC red {TP.auc(yd[ev], pe):.4f} | AUC lectura C {TP.auc(yd[ev], ph):.4f} | {json.dumps(coef)[:700]}', flush=True)
        if humo: continue
        ens, hib = np.mean(PE, 0), np.mean(PH, 0)
        np.savez(f, ev=ev, ens=ens, hib=hib, PE=np.array(PE), PH=np.array(PH), meta=json.dumps(meta))
        print(f'{moneda}#b{jb} {arq}', json.dumps({'AUC_ENS': TP.auc(yd[ev], ens), 'AUC_HIB': TP.auc(yd[ev], hib), 'AUC_por_semilla_red': [TP.auc(yd[ev], p) for p in PE]}), flush=True)


def control():
    """Controles previos a ejecutar: (a) entradas('BTC') == tslif_puro.entradas() exactamente; (b) entrenar(RedV2) == tslif_v2.entrenar en humo
    (mismas predicciones y rasgos, bit a bit); (c) entradas('ETH'): etiqueta y bloques iguales a los de la comparativa (pred_ETH.npz)."""
    TP.recursos.limitar()
    X0, y0, B0 = TP.entradas(); X1, y1, B1 = entradas('BTC')
    assert np.array_equal(X0, X1) and np.array_equal(y0, y1) and B0 == B1, 'entradas(BTC) distinta de tslif_puro'
    s = B0[3]; r0 = V2.entrenar(X0, y0, s, 20261201 + s, humo=True); r1 = entrenar(V2.RedV2, X0, y0, s, 20261201 + s, humo=True)
    for k_, a_, b_ in (('pe', r0[0], r1[0]), ('Fc', r0[3], r1[3]), ('Fe', r0[4], r1[4])): assert np.array_equal(a_, b_), f'V2 no reproducido: {k_}'
    XE, yE, BE = entradas('ETH'); z = np.load(os.path.join(TP.REPO, 'logs_cloud', 'hm', 'mejoras', 'pred_ETH.npz'))
    assert np.array_equal(yE[:-1].astype(int), z['yd'][:-1].astype(int)) and BE == [int(b) for b in z['bloques']], 'ETH distinta de la comparativa'
    rd = entrenar(RedDH2, XE, yE, BE[0], 20261201 + BE[0], humo=True)
    print('CONTROL OK', json.dumps({'n_ETH': len(yE), 'bloques_ETH': BE, 'C_ETH': XE.shape[1], 'humo_DH2_AUC': TP.auc(yE[rd[1]], rd[0]), 'coef_DH2': rd[6]})[:1500], flush=True)


if __name__ == '__main__':
    control() if sys.argv[1] == 'control' else main(*sys.argv[1:])
