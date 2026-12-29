"""TSLIF-V2 (plans/PREREG_CLOUD_TSLIF_V2.md): mejoras de TS-LIF puro dirigidas por el diagnostico de TSLIF-PURO (alfa no se movio; sobreajuste; 1 semilla).
Misma red, entradas, bloques y codificador que tslif_puro.py; cambia SOLO el entrenamiento y la lectura:
  (1) lr 10x para los coeficientes de la dinamica (alfa, beta, gamma, kappa del codificador y de la capa recurrente), sin weight decay;
  (2) AdamW con weight decay 1e-2 para los pesos (conv, BN, W_in, W_rec, lectura) y dropout 0,1 en la entrada de la lectura;
  (3) 3 semillas por bloque (20261201 + s + 1000 j), promedio de probabilidades  -> brazo V2-ENS;
  (4) lectura de E20 sobre los estados aprendidos: [media de s_mix en la ultima vela, v_s final] (256) estandarizados con filas < s-1 ->
      logistica con la REGLA DE C (hr_ablacion_rsp.logistica_regla_C), promedio de las 3 semillas  -> brazo V2-HIB.
Uso: python tslif_v2.py <dir_salida> <bloque> [humo]"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tslif_puro as TP
import numpy as np, torch, torch.nn as nn

LR_DIN, WD, DROPOUT, SEMILLAS = 10 * TP.LR, 1e-2, 0.1, 3


class RedV2(TP.RedTSLIF):
    def __init__(self, C):
        super().__init__(C); self.drop = nn.Dropout(DROPOUT)
    def rasgos(self, X):
        """Igual que RedTSLIF.forward pero devuelve los 256 rasgos de la lectura ([acc, vs])."""
        B, T, C = X.shape; x = nn.functional.pad(X.transpose(1, 2), (2, 0))
        cur = self.bn(self.conv(x)).view(B, C, self.Ts, T).permute(3, 2, 0, 1).reshape(T * self.Ts, B, C)
        S, _ = self.enc(cur)
        a1, a2, b1, b2, g1, g2, k = self.rec.coef(); H = self.win.out_features
        vd = vs = sd = ss = smix = acc = X.new_zeros(B, H)
        for t in range(T * self.Ts):
            c = self.win(S[t]) + self.wrec(smix)
            vd = a1 * vd + b1 * vs + (1 - a1) * c - g1 * sd; vs = a2 * vs + b2 * vd + (1 - a2) * c - g2 * ss
            sd = TP.Espiga.apply(vd - 1.0); ss = TP.Espiga.apply(vs - 1.0); smix = k * sd + (1 - k) * ss
            if t >= (T - 1) * self.Ts: acc = acc + smix / self.Ts
        return torch.cat([acc, vs], 1)
    def forward(self, X):
        return self.sal(self.drop(self.rasgos(X))).squeeze(1)


def entrenar(X, yd, s, semilla, humo=False):
    tr = np.arange(TP.T_CTX, s - 1); n6, n8 = int(len(tr) * 0.6), int(len(tr) * 0.8)                # division temporal ANIDADA (revisión r131):
    a, b, cl = tr[:n6], tr[n6:n8], tr[n8:]; ev = np.arange(s, s + TP.LB)                               # a = red, b = epoca, cl = lectura (la red nunca lo ve)
    if humo: a, b, cl, ev = a[-640:], b[-256:], cl[-512:], ev[:256]
    torch.manual_seed(semilla); red = RedV2(X.shape[1])
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in ('a1', 'a2', 'b1', 'b2', 'g1', 'g2', 'k')]; ids = {id(p) for p in din}
    resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din, 'lr': LR_DIN, 'weight_decay': 0.0}, {'params': resto, 'lr': TP.LR, 'weight_decay': WD}])
    lossf = nn.BCEWithLogitsLoss(); g = np.random.default_rng(semilla); mejor, est, sin, hist = 1e9, None, 0, []
    for ep in range(1 if humo else TP.MAX_EP):
        red.train(); t0 = time.process_time(); perm = g.permutation(a); L = 0.0
        for j in range(0, len(perm), TP.BATCH):
            q = perm[j:j + TP.BATCH]; opt.zero_grad(); lo = lossf(red(TP.ventanas(X, q)), torch.from_numpy(yd[q])); lo.backward(); opt.step(); L += float(lo) * len(q)
        red.eval()
        with torch.no_grad(): pv = torch.cat([red(TP.ventanas(X, b[j:j + 256])) for j in range(0, len(b), 256)])
        lv = float(lossf(pv, torch.from_numpy(yd[b]))); hist.append({'ep': ep, 'loss_tr': L / len(a), 'loss_val': lv, 'cpu_s': time.process_time() - t0})
        print(f'bloque {s} semilla {semilla} ep {ep} loss_tr {L / len(a):.5f} loss_val {lv:.5f} {time.process_time() - t0:.0f}s', flush=True)
        if lv < mejor - 1e-5: mejor, est, sin = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0
        else:
            sin += 1
            if sin >= TP.PACIENCIA: break
    red.load_state_dict(est); red.eval()
    with torch.no_grad():
        pe = torch.sigmoid(torch.cat([red(TP.ventanas(X, ev[j:j + 256])) for j in range(0, len(ev), 256)])).numpy()
        Fc = torch.cat([red.rasgos(TP.ventanas(X, cl[j:j + 256])) for j in range(0, len(cl), 256)]).numpy()
        Fe = torch.cat([red.rasgos(TP.ventanas(X, ev[j:j + 256])) for j in range(0, len(ev), 256)]).numpy()
    a1 = torch.sigmoid(red.rec.a1).detach().numpy()
    return pe, ev, cl, Fc, Fe, hist, {'alfa1_p50': float(np.median(a1)), 'alfa1_min': float(a1.min()), 'alfa1_max': float(a1.max()),
                                  'kappa_p50': float(np.median(torch.sigmoid(red.rec.k).detach().numpy()))}


def lectura_C(Fc, yc, Fe):
    """Regla de C (rejilla REJ de hr_ablacion_rsp) SOLO con las filas cl, que la red nunca vio (ni para pesos ni para la epoca): C por log-loss en el
    ultimo 30 % de cl (temporal), ajuste final con todo cl, prediccion del bloque. Estandarizacion con estadisticas de cl."""
    from sklearn.linear_model import LogisticRegression
    from hr_ablacion_rsp import REJ
    k = int(len(yc) * 0.7); ll = []
    est = lambda M, ref: np.clip((M - ref.mean(0)) / (ref.std(0) + 1e-9), -10, 10)                    # r132: estadisticas SOLO de las filas de ajuste
    for C in REJ:
        q = np.clip(LogisticRegression(C=C, max_iter=3000).fit(est(Fc[:k], Fc[:k]), yc[:k]).predict_proba(est(Fc[k:], Fc[:k]))[:, 1], 1e-9, 1 - 1e-9); yb = yc[k:]
        ll.append(float(-(yb * np.log(q) + (1 - yb) * np.log(1 - q)).mean()))
    C = min(zip(ll, REJ))[1]                                                                          # ajuste final con todo cl y sus estadisticas
    return LogisticRegression(C=C, max_iter=3000).fit(est(Fc, Fc), yc).predict_proba(est(Fe, Fc))[:, 1], float(C)


def main(salida, jb, humo=None):
    import recursos; recursos.limitar(); os.makedirs(salida, exist_ok=True)
    X, yd, Bq = TP.entradas(); jb = int(jb); s = Bq[jb]; f = os.path.join(salida, f'tslif_v2_b{jb}.npz')
    if os.path.exists(f) and not humo: print('ya existe', f); return
    PE, PH, meta = [], [], []
    for j in range(SEMILLAS if not humo else 1):
        sem = 20261201 + s + 1000 * j; pe, ev, cl, Fc, Fe, hist, coef = entrenar(X, yd, s, sem, humo=bool(humo))
        PE.append(pe); meta.append({'semilla': sem, 'historial': hist, 'coef': coef})
        ph, C = lectura_C(Fc, yd[cl], Fe); PH.append(ph); meta[-1]['C_hib'] = C
        print(f'bloque {jb} semilla {sem} AUC red {TP.auc(yd[ev], pe):.4f}' + (f' | AUC lectura C {TP.auc(yd[ev], PH[-1]):.4f}' if PH else ''), flush=True)
    if humo: return
    ens, hib = np.mean(PE, 0), np.mean(PH, 0)
    np.savez(f, ev=ev, ens=ens, hib=hib, PE=np.array(PE), PH=np.array(PH), meta=json.dumps(meta))
    print(f'BTC#b{jb}', json.dumps({'AUC_V2_ENS': TP.auc(yd[ev], ens), 'AUC_V2_HIB': TP.auc(yd[ev], hib), 'AUC_por_semilla_red': [TP.auc(yd[ev], p) for p in PE],
                                    'AUC_por_semilla_hib': [TP.auc(yd[ev], p) for p in PH], 'coef': [m_['coef'] for m_ in meta]}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
