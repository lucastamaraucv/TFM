"""ADAPTACION TS-LIF PARA CLASIFICACION (RNN TS-LIF; no es una reproduccion fiel del TS-GRU del articulo, revisión r128) de Feng et al., ICLR 2025, entrenada de extremo a extremo para la direccion de BTC a 2 h (plans/PREREG_CLOUD_TSLIF_PURO.md).
Fiel al articulo: neurona de dos compartimentos ec. (5)-(6) con TODOS los coeficientes aprendibles (alfa, beta, gamma, kappa), v_th = 1,0 (A.3),
codificador de espigas S = SNN(BN(Conv(X))) con T_s segmentos por paso (ec. 23, A.12), backbone recurrente de 1 capa y 128 neuronas (tablas 4-5),
lr de {1e-4, 5e-4} y batch 64 (tabla 5). Lo que el PDF no fija se declara: gradiente sustituto arctan (alfa 2, codigo oficial), kernel 3, T_s 4,
contexto 24 velas, perdida BCE (direccion), Adam, parada temprana en el ultimo 20 % del entrenamiento.
Mismas entradas que E20-A0C (62 indicadores escalados + canales C22 + retorno acotado) y mismos bloques de BTC que la comparativa de 34 modelos.
Uso: python tslif_puro.py <dir_salida> [bloques=3,4,5,6] [humo]"""
import json, math, os, sys, time
REPO = r'E:\TS-LIF'                                                                       # datos y modulos auxiliares del repositorio principal (solo lectura)
for _p in (os.path.join(REPO, 'code', 'cloud'), os.path.join(REPO, 'code', 'temp_scripts'), os.path.join(REPO, 'code')):
    if _p not in sys.path: sys.path.insert(0, _p)
import recursos
import numpy as np, torch, torch.nn as nn

torch.set_num_threads(1); torch.manual_seed(20261201)
T_CTX, T_S, H_OC, LR, BATCH, MAX_EP, PACIENCIA, LB = 24, 4, 128, 5e-4, 64, 20, 3, 3000
COEF_EXTRA = None                                                                         # gancho opcional (TSLIF-DH): coeficientes adicionales de la red


class Espiga(torch.autograd.Function):
    """Heaviside hacia delante; gradiente sustituto arctan: d/dx = (a/2) / (1 + (pi/2 * a * x)^2), a = 2 (codigo oficial de TS-LIF)."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return (x >= 0).to(x.dtype)
    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors; a = 2.0; return g * (a / 2) / (1 + (math.pi / 2 * a * x) ** 2)


class TSLIF(nn.Module):
    """Neurona TS-LIF del articulo, ec. (5)-(6); coeficientes aprendibles por neurona. Inicio = ejemplo de separacion de frecuencias del articulo
    (alfa1 0,95; alfa2 0,05; beta1 0; beta2 -0,9; p. 7); gamma inicial 0,5 (codigo oficial); kappa inicial 0,5. alfa y kappa en (0,1) por sigmoide;
    gamma >= 0 por softplus (el PDF no dice como restringe los rangos: se declara)."""
    def __init__(self, n):
        super().__init__(); lg = lambda p: math.log(p / (1 - p)); isp = lambda v: math.log(math.expm1(v))
        self.a1 = nn.Parameter(torch.full((n,), lg(0.95))); self.a2 = nn.Parameter(torch.full((n,), lg(0.05)))
        self.b1 = nn.Parameter(torch.zeros(n)); self.b2 = nn.Parameter(torch.full((n,), -0.9))
        self.g1 = nn.Parameter(torch.full((n,), isp(0.5))); self.g2 = nn.Parameter(torch.full((n,), isp(0.5))); self.k = nn.Parameter(torch.zeros(n))
    def coef(self):
        sp = nn.functional.softplus
        return torch.sigmoid(self.a1), torch.sigmoid(self.a2), self.b1, self.b2, sp(self.g1), sp(self.g2), torch.sigmoid(self.k)
    def forward(self, c, estado=None):
        """c: (pasos, B, n) corriente. Devuelve s_mix (pasos, B, n) y el estado final (vd, vs, sd, ss)."""
        a1, a2, b1, b2, g1, g2, k = self.coef(); P, B, n = c.shape
        vd, vs, sd, ss = estado if estado is not None else (c.new_zeros(B, n),) * 4
        out = []
        for t in range(P):
            vd = a1 * vd + b1 * vs + (1 - a1) * c[t] - g1 * sd                    # ec. (5) dendrita
            vs = a2 * vs + b2 * vd + (1 - a2) * c[t] - g2 * ss                    # ec. (5) soma (usa vd[t])
            sd = Espiga.apply(vd - 1.0); ss = Espiga.apply(vs - 1.0)              # v_th = 1,0
            out.append(k * sd + (1 - k) * ss)                                     # ec. (6)
        return torch.stack(out), (vd, vs, sd, ss)


class RedTSLIF(nn.Module):
    """Codificador S = TSLIF(BN(Conv(X))) con T_s segmentos (ec. 23) + capa recurrente TS-LIF de H neuronas (backbone RNN de 1 capa) + lectura lineal."""
    def __init__(self, C, H=H_OC, Ts=T_S):
        super().__init__(); self.C, self.Ts = C, Ts
        self.conv = nn.Conv1d(C, C * Ts, kernel_size=3, groups=C)                  # cada canal con T_s nucleos -> T_s corrientes por paso (A.12)
        self.bn = nn.BatchNorm1d(C * Ts); self.enc = TSLIF(C)
        self.win = nn.Linear(C, H); self.wrec = nn.Linear(H, H, bias=False); self.rec = TSLIF(H); self.sal = nn.Linear(2 * H, 1)
    def forward(self, X):
        """X: (B, T, C) -> logit (B,). Convolucion CAUSAL: relleno de 2 pasos a la izquierda."""
        B, T, C = X.shape; x = nn.functional.pad(X.transpose(1, 2), (2, 0))
        cur = self.bn(self.conv(x)).view(B, C, self.Ts, T).permute(3, 2, 0, 1).reshape(T * self.Ts, B, C)   # micro-pasos t*T_s + s
        S, _ = self.enc(cur)
        a1, a2, b1, b2, g1, g2, k = self.rec.coef(); H = self.win.out_features
        vd = vs = sd = ss = X.new_zeros(B, H); smix = X.new_zeros(B, H); acc = X.new_zeros(B, H)
        for t in range(T * self.Ts):                                               # capa recurrente: c = W_in S + W_rec s_mix(t-1)
            c = self.win(S[t]) + self.wrec(smix)
            vd = a1 * vd + b1 * vs + (1 - a1) * c - g1 * sd; vs = a2 * vs + b2 * vd + (1 - a2) * c - g2 * ss
            sd = Espiga.apply(vd - 1.0); ss = Espiga.apply(vs - 1.0); smix = k * sd + (1 - k) * ss
            if t >= (T - 1) * self.Ts: acc = acc + smix / self.Ts                 # media de s_mix en los T_s segmentos de la ultima vela
        return self.sal(torch.cat([acc, vs], 1)).squeeze(1)                        # lectura: tasa de la ultima vela + potencial somatico final


def entradas():
    import hm_ranking_modelos as H
    from indicadores62 import escalar
    from e20e22_canales import canales
    nombre, r, I62, bloques, n_esc, *_ = next(iter(H.series())); assert nombre == 'BTC'; i = np.arange(len(r))
    esc = float(np.std(r[1:n_esc])); cb = 2.0 * np.tanh(r / esc / 2.0)
    X = np.hstack([escalar(I62, i < n_esc), canales(r, [5, 22, 60]), cb[:, None]]).astype(np.float32); X = np.nan_to_num(X)
    yd = np.zeros(len(r), np.float32); yd[:-1] = (r[1:] > 0); return X, yd, [int(b) for b in bloques]


def ventanas(X, idx):
    return torch.from_numpy(np.stack([X[t - T_CTX + 1:t + 1] for t in idx]))


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def un_bloque(X, yd, s, humo=False):
    """Entrena con t < s - 1 (etiqueta y_t = 1{r_{t+1} > 0} conocida antes de s), validacion = ultimo 20 %, evalua t en [s, s + LB)."""
    tr = np.arange(T_CTX, s - 1); c_ = int(len(tr) * 0.8); a, b = tr[:c_], tr[c_:]; ev = np.arange(s, s + LB)
    if humo: a, b, ev = a[-640:], b[-256:], ev[:256]
    torch.manual_seed(20261201 + s); red = RedTSLIF(X.shape[1]); opt = torch.optim.Adam(red.parameters(), lr=LR); lossf = nn.BCEWithLogitsLoss(); g = np.random.default_rng(20261201 + s)
    mejor, est, sin_mejora, hist = 1e9, None, 0, []
    for ep in range(1 if humo else MAX_EP):
        red.train(); t0 = time.process_time(); perm = g.permutation(a); L = 0.0
        for j in range(0, len(perm), BATCH):
            q = perm[j:j + BATCH]; opt.zero_grad(); lo = lossf(red(ventanas(X, q)), torch.from_numpy(yd[q])); lo.backward(); opt.step(); L += float(lo) * len(q)
        red.eval()
        with torch.no_grad(): pv = torch.cat([red(ventanas(X, b[j:j + 256])) for j in range(0, len(b), 256)])
        lv = float(lossf(pv, torch.from_numpy(yd[b]))); hist.append({'ep': ep, 'loss_tr': L / len(a), 'loss_val': lv, 'cpu_s': time.process_time() - t0})
        print(f'bloque {s} ep {ep} loss_tr {L / len(a):.5f} loss_val {lv:.5f} {time.process_time() - t0:.0f}s RAM {recursos.ram_mb():.0f} MB', flush=True)
        if lv < mejor - 1e-5: mejor, est, sin_mejora = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA: break
    red.load_state_dict(est); red.eval()
    with torch.no_grad(): pe = torch.sigmoid(torch.cat([red(ventanas(X, ev[j:j + 256])) for j in range(0, len(ev), 256)])).numpy()
    a1, a2, b1, b2, g1, g2, k = (v.detach().numpy() for v in red.rec.coef())
    estab = {}
    for nom, capa in (('recurrente', red.rec), ('codificador', red.enc)):                          # estabilidad de la parte homogenea (ec. 10-13) con los coeficientes aprendidos
        A1, A2, B1, B2 = (v.detach().numpy().astype(float) for v in capa.coef()[:4]); tr_ = A1 + A2 + B1 * B2; de = A1 * A2
        lam = np.abs(np.stack([(tr_ + np.sqrt(tr_ ** 2 - 4 * de + 0j)) / 2, (tr_ - np.sqrt(tr_ ** 2 - 4 * de + 0j)) / 2], 1)).max(1)
        estab[nom] = {'lambda_max': float(lam.max()), 'frac_estables': float((lam < 1).mean()), 'memoria_p50_pasos': float(np.median(-1 / np.log(np.clip(lam, 1e-9, 0.999999))))}
    extra = COEF_EXTRA(red) if COEF_EXTRA is not None else {}
    return pe, ev, hist, {'estabilidad': estab, **extra, 'alfa1_p50': float(np.median(a1)), 'alfa1_min': float(a1.min()), 'alfa1_max': float(a1.max()), 'alfa2_p50': float(np.median(a2)),
                          'beta2_p50': float(np.median(b2)), 'kappa_p50': float(np.median(k))}


def main(salida, bloques='3,4,5,6', humo=None):
    recursos.limitar(); os.makedirs(salida, exist_ok=True); X, yd, B = entradas(); res = {}
    for jb in [int(x) for x in bloques.split(',')]:
        s = B[jb]; f = os.path.join(salida, f'tslif_puro_b{jb}.npz')
        if os.path.exists(f) and not humo:                                                       # reanudacion: se incorpora el bloque ya calculado (r128)
            z = np.load(f, allow_pickle=True); res[f'BTC#b{jb}'] = {'AUC': auc(yd[z['ev']], z['pe']), 'n_ev': int(len(z['ev'])), 'reanudado': True,
                                                                     **json.loads(str(z['meta']))}; continue
        pe, ev, hist, coef = un_bloque(X, yd, s, humo=bool(humo))
        res[f'BTC#b{jb}'] = {'AUC': auc(yd[ev], pe), 'n_ev': int(len(ev)), 'historial': hist, 'coeficientes_aprendidos_capa_recurrente': coef}
        if not humo: np.savez(f, pe=pe, ev=ev, meta=json.dumps({'historial': hist, 'coeficientes_aprendidos_capa_recurrente': coef}))
        print(f'BTC#b{jb}', json.dumps({k: v for k, v in res[f'BTC#b{jb}'].items() if k != 'historial'}), flush=True)
    json.dump(res, open(os.path.join(salida, 'TSLIF_PURO_humo.json' if humo else 'TSLIF_PURO.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
