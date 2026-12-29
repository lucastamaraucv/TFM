"""TIALIF-2H (plans/PREREG_CLOUD_TIALIF_2H_ETH.md): la TIA-LIF SIN FUGA del proyecto (rama experiment/tialif-sinfuga-v1, tialif/tia_lif_sinfuga.py,
configuracion TL-3: clasificacion, etiqueta r > 0, d_model 32) PORTADA al protocolo de la comparativa de 34 modelos a 2 h, con el regimen de V2.
Arquitectura (igual que tia_lif_sinfuga.TIALIFRegressor; ecuaciones TS-1..TS-81 del proyecto):
  codificador continuo [sigmoid(x), sigmoid(-x)] repetido en Ts = 6 micro-pasos -> in_proj (sesgo 0) + PE sinusoidal * pe_scale -> TS-LIF (embed)
  -> atencion TIA de 4 cabezas (Q/K/V por TS-LIF, similitud por coincidencia de espigas de dendrita y soma, sesgo de posicion relativa, mascara CAUSAL,
     ganador-se-lo-lleva iterativo de 6 pasos, salida por TS-LIF por cabeza, W_o + TS-LIF) -> compuerta causal g_t -> residual z = s0 + g_t * atencion
  -> FFN de espigas (3 TS-LIF) -> lectura: media causal de las ultimas K = 10 posiciones (MLP + LayerNorm) + lectura de la atencion + salto lineal de x.
  Las neuronas TS-LIF de TIA-LIF tienen coeficientes ESCALARES por modulo (por cabeza en la atencion), beta1 = 0 fijo y umbrales aprendibles; su estado
  empieza en 0 en cada posicion: la memoria entre velas la da la atencion, no la recurrencia.
Diferencias DECLARADAS frente a tia_lif_sinfuga.py (todas fijadas antes de ver ETH):
  (1) entradas = las de E20-A0C y de las variantes TS-LIF (tslif_dh2.entradas: 62 indicadores escalados + canales C22 + retorno acotado), no el CSV diario;
  (2) contexto de 64 velas de 2 h (seq_len 64 del original);
  (3) 1 logit con BCE en lugar de 2 logits con softmax (equivalente para 2 clases); mismas perdidas auxiliares (atencion 0,1, Schur 0,01, corrientes 0,001,
      desviacion minima de la probabilidad 0,001 con objetivo 0,02), peso 2 en la ultima posicion y pesos de clase 'balanced';
  (4) regimen V2: division anidada 60/20/20 (red / parada temprana / lectura), AdamW wd 1e-2 (sin wd en w_q, w_k -regla TIA-LIF 1- ni en los escalares
      de la dinamica), dropout 0,1 antes de las lecturas, parada temprana por la BCE de la ULTIMA posicion (paciencia 3, maximo 20 epocas), 3 semillas;
  (5) lectura HIB: logistica con la regla de C sobre los 64 rasgos aprendidos de la ultima posicion [o_last_k, media de la atencion].
  Sin ReduceLROnPlateau (paciencia 25 > 20 epocas: inerte) y sin torch.compile ni DirectML. Recorte de gradiente 0,5 y proyeccion de Schur como el original.
Uso: python tialif_2h.py <dir_salida> <moneda> [bloques=0,1,2,3] [humo]
     python tialif_2h.py control                       (causalidad, independencia del lote, tasas al inicio y tiempo por lote; BTC, datos de desarrollo)
     python tialif_2h.py diag <dir_salida> [moneda=BTC] [bloque=3]   (1 semilla completa: tasas de espigas por capa tras entrenar)"""
import json, math, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tslif_puro as TP                                                                   # importa recursos antes que numpy
import tslif_v2 as V2
import tslif_dh2 as DH2
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

T_CTX, TS, ATT, DM, DFF, NH, CMAX, KR = 64, 6, 6, 32, 64, 4, 10.0, 10
LR, WD, DROP, BATCH, MAX_EP, PAC, SEMILLAS = 1e-3, 1e-2, 0.1, 64, 20, 3, 3
LAST_W, L_ATT, L2, L3, LPS, MIN_PS, SCHUR_M, CLIP = 2.0, 0.1, 0.01, 0.001, 0.001, 0.02, 0.1, 0.5
DIN = ('p_alpha1', 'p_alpha2', 'beta2', 'p_gamma1', 'p_gamma2', 'p_vth', 'p_vth_d', 'p_kappa', 'p_omega', 'p_alpha1_att', 'p_alpha2_att', 'beta1_att', 'beta2_att',
       'p_gamma1_att', 'p_gamma2_att', 'p_vth_att', 'p_kappa_att', 'delta_d', 'delta_s', 'p_kappa_out', 'pe_scale', 'rpb')      # escalares de la dinamica: sin wd


class Escalon(torch.autograd.Function):
    """TS-14..TS-16: Heaviside hacia delante; gradiente sustituto alpha / (beta + x^2) con alpha = beta = 1 (spike_fn del original)."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return (x >= 0).to(x.dtype)
    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors; return g / (1.0 + x * x)


class MaxLSE(torch.autograd.Function):
    """TS-44: maximo exacto hacia delante; gradiente softmax(x / 0,1) hacia atras (max_with_lse_grad del original)."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return x.max(-1, keepdim=True).values
    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors; return g * torch.softmax(x / 0.1, -1)


class TSLIF(nn.Module):
    """TS-1..TS-5 (tia_lif_sinfuga.TSLIF): coeficientes escalares (nh = 1) o uno por cabeza (nh > 1, cabeza en la dimension 1); beta1 = 0 fijo;
    beta2 acotado a [-2; 0,5]; umbral de dendrita y de soma separados (softplus + 1e-3); reinicio gamma * v_th * s. c: [..., Ts]."""
    def __init__(self, nh=1, a1=0.95, a2=0.05, vth=0.0):
        super().__init__(); lg = lambda p: math.log(p / (1 - p)); f = lambda v: nn.Parameter(torch.full((nh,), float(v)))
        self.nh = nh; self.p_alpha1, self.p_alpha2 = f(lg(a1)), f(lg(a2)); self.register_buffer('beta1', torch.zeros(nh)); self.beta2 = f(-0.2)
        self.p_gamma1, self.p_gamma2 = f(-1.5), f(-1.5); self.p_vth, self.p_vth_d, self.p_kappa = f(vth), f(vth), f(0.0)
    def params(self):
        sp = F.softplus
        return (torch.sigmoid(self.p_alpha1), torch.sigmoid(self.p_alpha2), self.beta1, self.beta2.clamp(-2.0, 0.5), sp(self.p_gamma1), sp(self.p_gamma2),
                sp(self.p_vth) + 1e-3, torch.sigmoid(self.p_kappa), sp(self.p_vth_d) + 1e-3)
    def schur(self):
        a1, a2, b1, b2 = self.params()[:4]; return torch.relu(a1 + a2 + b1 * b2 - (1.0 + a1 * a2) + SCHUR_M)
    def forward(self, c):
        shp = ((1, self.nh) + (1,) * (c.dim() - 3)) if self.nh > 1 else (1,) * (c.dim() - 1)
        a1, a2, b1, b2, g1, g2, vts, k, vtd = (p.view(shp) for p in self.params())
        vd = vs = sd = ss = torch.zeros_like(c[..., 0]); SD, SS, SM = [], [], []
        for t in range(c.shape[-1]):
            ct = c[..., t]
            vd = a1 * vd + b1 * vs + (1 - a1) * ct - g1 * vtd * sd; sd = Escalon.apply(vd - vtd)          # TS-1, TS-2
            vs = a2 * vs + b2 * vd + (1 - a2) * ct - g2 * vts * ss; ss = Escalon.apply(vs - vts)          # TS-3, TS-4
            SD.append(sd); SS.append(ss); SM.append(k * sd + (1 - k) * ss)                                # TS-5
        return torch.stack(SD, -1), torch.stack(SS, -1), torch.stack(SM, -1)


def lineal_t(capa, x):
    """[B, T, D, Ts] -> [B, T, D', Ts] (linear_over_time del original)."""
    return capa(x.transpose(-1, -2)).transpose(-1, -2)


class AtencionTIA(nn.Module):
    """MultiHeadTIAAttention vectorizada del original (la que se ejecutaba): por cabeza w_q, w_k (ortogonales, ganancia 1,5, sesgo 0), w_v; TS-LIF de Q
    (v_th soma 0,475, dendrita 0,128), K (0,220 / 0,128), V (0,128 / 0,693) y de salida (0,128 / 0,128); TS-33..TS-56; W_o + TS-LIF (TS-66, TS-67)."""
    def __init__(self, d=DM, H=NH, Ts=TS, A=ATT, T=T_CTX):
        super().__init__(); dk = d // H; self.H, self.dk, self.A, self.R = H, dk, A, T
        self.w_q = nn.ModuleList(nn.Linear(d, dk) for _ in range(H)); self.w_k = nn.ModuleList(nn.Linear(d, dk) for _ in range(H)); self.w_v = nn.ModuleList(nn.Linear(d, dk) for _ in range(H))
        with torch.no_grad():
            for l in list(self.w_q) + list(self.w_k): nn.init.orthogonal_(l.weight, gain=1.5); nn.init.zeros_(l.bias)
        self.ts_q, self.ts_k, self.ts_v, self.ts_out = TSLIF(H), TSLIF(H), TSLIF(H), TSLIF(H, vth=-2.0)
        with torch.no_grad():
            self.ts_q.p_vth.fill_(-0.5); self.ts_k.p_vth.fill_(-1.3); self.ts_v.p_vth.fill_(-2.0); self.ts_q.p_vth_d.fill_(-2.0); self.ts_k.p_vth_d.fill_(-2.0)
        f = lambda v: nn.Parameter(torch.full((H,), float(v)))
        self.rpb = nn.Parameter(torch.zeros(H, 2 * T + 1)); self.p_omega = f(0.0)
        self.p_alpha1_att, self.p_alpha2_att, self.beta1_att, self.beta2_att = f(0.0), f(-2.0), f(0.0), f(0.0)
        self.p_gamma1_att, self.p_gamma2_att, self.p_vth_att, self.p_kappa_att = f(-1.5), f(-1.5), f(0.0), f(0.0)
        self.delta_d, self.delta_s, self.p_kappa_out = f(0.010), f(0.010), f(0.0)
        self.w_o = nn.Linear(d, d); self.ts_o = TSLIF(1, vth=-2.0)
    def schur_att(self):
        a1 = torch.sigmoid(self.p_alpha1_att.clamp(max=0.0)); a2 = torch.sigmoid(self.p_alpha2_att)              # att_params() del original (con el recorte)
        return torch.relu(a1 + a2 + self.beta1_att * self.beta2_att - (1.0 + a1 * a2) + SCHUR_M), a1, a2
    def forward(self, s, diag=None):
        B, T, D, Ts = s.shape; H, dk = self.H, self.dk
        cv = torch.tril(torch.ones(T, T, dtype=s.dtype))[None, None]                                              # mascara causal j <= i
        proy = lambda capas: torch.stack([lineal_t(l, s) for l in capas], 1)                                      # [B, H, T, dk, Ts]
        c_q, c_k, c_v = proy(self.w_q), proy(self.w_k), proy(self.w_v)
        q_sd, q_ss, _ = self.ts_q(c_q); k_sd, k_ss, _ = self.ts_k(c_k); v_sd, v_ss, _ = self.ts_v(c_v)
        om = torch.sigmoid(self.p_omega)[None, :, None, None]
        sim = om * torch.einsum('bhikt,bhjkt->bhij', q_sd, k_sd) + (1 - om) * torch.einsum('bhikt,bhjkt->bhij', q_ss, k_ss)   # TS-33..TS-35
        idx = torch.arange(T); rel = (idx[:, None] - idx[None, :]).clamp(-self.R, self.R) + self.R
        score = sim / (dk * Ts) + self.rpb[:, rel][None] + torch.where(cv > 0, 0.0, -1e9)                         # TS-36 + sesgo relativo + causalidad
        b4 = lambda v: v[None, :, None, None]
        a1, a2, b1, b2 = b4(torch.sigmoid(self.p_alpha1_att.clamp(max=0.0))), b4(torch.sigmoid(self.p_alpha2_att)), b4(self.beta1_att), b4(self.beta2_att)   # revisión r170: el
        # forward vectorizado del original NO recortaba p_alpha1_att y la proyeccion de Schur si: aqui se recorta en los dos sitios (alfa1 <= 0,5), como att_params()
        g1, g2, vt, ka = b4(F.softplus(self.p_gamma1_att)), b4(F.softplus(self.p_gamma2_att)), b4(F.softplus(self.p_vth_att) + 1e-3), b4(torch.sigmoid(self.p_kappa_att))
        dd, ds = b4(self.delta_d.clamp(1e-4, 0.010)), b4(self.delta_s.clamp(1e-4, 0.010))
        ud = us = sd = ss = acc = torch.zeros_like(score)
        for _ in range(self.A):                                                                                   # ganador-se-lo-lleva iterativo TS-38..TS-49
            ud = a1 * ud + b1 * us + (1 - a1) * score - g1 * vt * sd; tau_d = (MaxLSE.apply(ud) - dd).clamp(max=1.5); sd = Escalon.apply(ud - tau_d) * cv
            us = a2 * us + b2 * ud + (1 - a2) * score - g2 * vt * ss; tau_s = (MaxLSE.apply(us) - ds).clamp(max=1.5); ss = Escalon.apply(us - tau_s) * cv
            acc = acc + ka * sd + (1 - ka) * ss; ud = ud - g1 * vt * sd; us = us - g2 * vt * ss
        acc = acc * cv; a = (acc / acc.sum(-1, keepdim=True).clamp(min=1e-8)).clamp(0.0, CMAX)                   # TS-50, TS-51
        ko = torch.sigmoid(self.p_kappa_out)[None, :, None, None, None]
        c_out = ko * torch.einsum('bhij,bhjkt->bhikt', a, v_sd) + (1 - ko) * torch.einsum('bhij,bhjkt->bhikt', a, v_ss)   # TS-56
        _, _, o_h = self.ts_out(c_out); multi = o_h.permute(0, 2, 1, 3, 4).reshape(B, T, H * dk, Ts)
        c_o = lineal_t(self.w_o, multi); _, _, o = self.ts_o(c_o)
        if diag is not None:
            for nom, x in (('q_sd', q_sd), ('q_ss', q_ss), ('k_sd', k_sd), ('k_ss', k_ss), ('v_sd', v_sd), ('v_ss', v_ss), ('att_out_h', o_h), ('wo', o)): diag.setdefault(nom, []).append(float(x.mean()))
            diag.setdefault('att_max_fila', []).append(float(a.max(-1).values.mean())); diag.setdefault('att_filas_activas', []).append(float((acc.sum(-1) > 0).float().mean()))
        return o, [c_q, c_k, c_v, c_out, c_o], [self.ts_q.schur(), self.ts_k.schur(), self.ts_v.schur(), self.ts_out.schur(), self.ts_o.schur(), self.schur_att()[0]]


class RedTIA(nn.Module):
    def __init__(self, C, T=T_CTX):
        super().__init__(); self.C, self.T = C, T
        self.in_proj = nn.Linear(2 * C, DM); nn.init.zeros_(self.in_proj.bias); self.ts_embed = TSLIF(1, vth=-2.0)
        pe = torch.zeros(T, DM); pos = torch.arange(T, dtype=torch.float)[:, None]; dv = torch.exp(torch.arange(0, DM, 2, dtype=torch.float) * (-math.log(10000.0) / DM))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * dv), torch.cos(pos * dv); self.register_buffer('pos_enc', pe); self.pe_scale = nn.Parameter(torch.tensor(0.3))
        self.attn = AtencionTIA(T=T)
        self.w1, self.w2 = nn.Linear(DM, DFF), nn.Linear(DFF, DM)
        self.ts_ff1, self.ts_ff2, self.ts_res = (TSLIF(1, a1=0.5, a2=0.5, vth=-2.0) for _ in range(3))
        self.readout = nn.Sequential(nn.Linear(DM, DM), nn.LayerNorm(DM), nn.GELU(), nn.Linear(DM, 1))
        self.readout_att = nn.Linear(DM, 1); self.readout_skip = nn.Linear(C, 1)
        for l in (self.readout_att, self.readout_skip): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        self.W_ta0 = nn.Linear(T, T // 4); self.W_ta1 = nn.Linear(T // 4, T); nn.init.zeros_(self.W_ta1.weight); nn.init.constant_(self.W_ta1.bias, 2.0)
        self.drop = nn.Dropout(DROP); self.diag = None
    def todo(self, x):
        """x: [B, T, C] -> logit por posicion [B, T], logit de la atencion [B, T], rasgos de la ultima posicion [B, 64], corrientes, terminos de Schur."""
        B, T, C = x.shape
        s_in = torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)                                              # codificador continuo (Run32): igual en los Ts micro-pasos,
        c_e = (self.in_proj(s_in) + self.pe_scale * self.pos_enc[None, :T])[..., None].expand(B, T, DM, TS)        # asi que in_proj se calcula una vez y se repite
        e_sd, e_ss, s0 = self.ts_embed(c_e)
        at, cur_a, sch_a = self.attn(s0, self.diag)
        pool = s0.mean(-1).mean(-1); m = torch.tril(torch.ones(T, T, dtype=x.dtype))
        g = 0.02 + 0.98 * torch.diagonal(torch.sigmoid(self.W_ta1(F.relu(self.W_ta0(pool[:, None, :] * m[None])))), dim1=1, dim2=2)   # compuerta causal SIN-FUGA
        z = s0 + at * g[..., None, None]                                                                           # residual TS-70 con compuerta
        c1 = lineal_t(self.w1, z); _, _, f1 = self.ts_ff1(c1); c2 = lineal_t(self.w2, f1); _, _, f2 = self.ts_ff2(c2)   # TS-71..TS-74
        r_sd, r_ss, out = self.ts_res(f2 + z)                                                                      # TS-75
        oa = out.mean(-1); cs = torch.cumsum(oa, 1); cs0 = torch.cat([torch.zeros_like(cs[:, :KR]), cs[:, :-KR]], 1)
        ok = (cs - cs0) / torch.clamp(torch.arange(1, T + 1), max=KR).view(1, -1, 1).to(x.dtype)                 # media causal de las ultimas K posiciones
        aa = at.mean(-1)
        la = self.readout_att(self.drop(aa))[..., 0]
        logit = self.readout(self.drop(ok))[..., 0] + la + self.readout_skip(x)[..., 0]
        if self.diag is not None:
            dg = self.diag
            for nom, v in (('embed_sd', e_sd), ('embed_ss', e_ss), ('res_sd', r_sd), ('res_ss', r_ss), ('ff1', f1), ('ff2', f2)): dg.setdefault(nom, []).append(float(v.mean()))
            dg.setdefault('embed_muertas', []).append(float((s0.amax((0, 1, 3)) == 0).float().mean())); dg.setdefault('res_muertas', []).append(float((out.amax((0, 1, 3)) == 0).float().mean()))
            dg.setdefault('g_t_media', []).append(float(g.mean()))
        cur = [c_e, s0] + cur_a + [c1, c2, f2 + z]
        sch = [self.ts_embed.schur()] + sch_a + [self.ts_ff1.schur(), self.ts_ff2.schur(), self.ts_res.schur()]
        return logit, la, torch.cat([ok[:, -1], aa[:, -1]], 1), cur, sch
    def forward(self, x):
        return self.todo(x)[0][:, -1]
    def rasgos(self, x):
        return self.todo(x)[2]


def ventanas(X, idx, T=T_CTX):
    return torch.from_numpy(np.stack([X[t - T + 1:t + 1] for t in idx]))


def proyectar_schur(red):
    """enforce_schur_projection del original: solo la atencion (las TS-LIF tienen beta1 = 0 fijo y se omiten)."""
    with torch.no_grad():
        _, a1, a2 = red.attn.schur_att(); mx = 1.0 + a1 * a2 - SCHUR_M - a1 - a2; b1, b2 = red.attn.beta1_att, red.attn.beta2_att
        for h in range(b1.shape[0]):
            if float(b1[h] * b2[h]) <= float(mx[h]): continue
            if abs(float(b1[h])) < 1e-6: b1[h] = 0.1
            b2[h] = mx[h] / b1[h]


def perdida(red, xb, yb, wn, wp):
    logit, la, _, cur, sch = red.todo(xb); T = logit.shape[1]
    w = torch.ones(T); w[-1] = LAST_W; w = w / w.mean()
    ce = lambda z: ((-(wp * yb * F.logsigmoid(z) + wn * (1 - yb) * F.logsigmoid(-z))) * w).mean()
    p = torch.sigmoid(logit); ps = torch.sqrt(torch.clamp((p - p.mean()).pow(2).mean(), min=1e-12))
    l_stab = torch.stack([v.pow(2).sum() for v in sch]).sum(); l_cur = torch.stack([torch.relu(c.abs() - CMAX).pow(2).sum() for c in cur]).sum()
    return ce(logit) + L_ATT * ce(la) + L2 * l_stab + L3 * l_cur + LPS * torch.relu(MIN_PS - ps).pow(2)


def predecir(red, X, idx, f='forward'):
    with torch.no_grad(): return torch.cat([getattr(red, f)(ventanas(X, idx[j:j + 256])) for j in range(0, len(idx), 256)])


def coef(red):
    out = {}
    for nom, mod in (('embed', red.ts_embed), ('q', red.attn.ts_q), ('k', red.attn.ts_k), ('v', red.attn.ts_v), ('att_out', red.attn.ts_out), ('wo', red.attn.ts_o), ('res', red.ts_res)):
        a1, a2, _, b2, _, _, vs, k, vd = (p.detach().numpy().astype(float).round(4).tolist() for p in mod.params()); out[nom] = {'a1': a1, 'a2': a2, 'b2': b2, 'vth_s': vs, 'vth_d': vd, 'kappa': k}
    out['omega'] = torch.sigmoid(red.attn.p_omega).detach().numpy().round(4).tolist(); out['pe_scale'] = float(red.pe_scale)
    return out


def entrenar(X, yd, s, semilla, humo=False):
    """Division anidada de V2 sobre las filas t con ventana completa (t >= 63) y etiqueta conocida antes de s (t < s - 1)."""
    tr = np.arange(T_CTX, s - 1); n6, n8 = int(len(tr) * 0.6), int(len(tr) * 0.8)
    a, b, cl = tr[:n6], tr[n6:n8], tr[n8:]; ev = np.arange(s, s + TP.LB)
    if humo: a, b, cl, ev = a[-640:], b[-256:], cl[-512:], ev[:256]
    torch.manual_seed(semilla); red = RedTIA(X.shape[1])
    n_pos = float(yd[a].sum()); wn, wp = len(a) / (2.0 * (len(a) - n_pos)), len(a) / (2.0 * n_pos)                 # 'balanced' del original
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in DIN]; sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': WD}], lr=LR)
    g = np.random.default_rng(semilla); mejor, est, sin, hist = 1e9, None, 0, []; Y = torch.from_numpy(yd)
    for ep in range(1 if humo else MAX_EP):
        red.train(); t0 = time.process_time(); perm = g.permutation(a); L = 0.0
        for j in range(0, len(perm), BATCH):
            q = perm[j:j + BATCH]; yb = torch.stack([Y[t - T_CTX + 1:t + 1] for t in q])
            opt.zero_grad(); lo = perdida(red, ventanas(X, q), yb, wn, wp); lo.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), CLIP); opt.step(); proyectar_schur(red); L += float(lo) * len(q)
        red.eval(); pv = predecir(red, X, b); lv = float(F.binary_cross_entropy_with_logits(pv, Y[b]))
        hist.append({'ep': ep, 'loss_tr': L / len(a), 'loss_val_ultima': lv, 'cpu_s': time.process_time() - t0})
        print(f'bloque {s} semilla {semilla} ep {ep} loss_tr {L / len(a):.5f} loss_val {lv:.5f} {time.process_time() - t0:.0f}s RAM {TP.recursos.ram_mb():.0f} MB', flush=True)
        TP.recursos.vigilar(f'bloque {s}')
        if lv < mejor - 1e-5: mejor, est, sin = lv, {k: v.clone() for k, v in red.state_dict().items()}, 0
        else:
            sin += 1
            if sin >= PAC: break
    red.load_state_dict(est); red.eval()
    lt = predecir(red, X, ev); pe = torch.sigmoid(lt).numpy(); Fc = predecir(red, X, cl, 'rasgos').numpy()
    with torch.no_grad(): ls = red.readout_skip(torch.from_numpy(X[ev]))[:, 0]                              # control DESCRIPTIVO (tras el diag): logit del salto lineal de x
    red.diag = {}; Fe = predecir(red, X, ev, 'rasgos').numpy(); dg = {k: float(np.mean(v)) for k, v in red.diag.items()}; red.diag = None
    return pe, ev, cl, Fc, Fe, hist, {'tasas_eval': dg, 'coef': coef(red), '_logits': (lt.numpy(), ls.numpy())}


def main(salida, moneda, bloques='0,1,2,3', humo=None):
    TP.recursos.limitar(); torch.set_num_threads(1); os.makedirs(salida, exist_ok=True)
    X, yd, Bq = DH2.entradas(moneda)
    for jb in [int(x) for x in bloques.split(',')]:
        s = Bq[jb]; f = os.path.join(salida, f'tialif_{moneda}_b{jb}.npz')
        if os.path.exists(f) and not humo: print('ya existe', f, flush=True); continue
        PE, PH, LT, LS, meta = [], [], [], [], []
        for j in range(SEMILLAS if not humo else 1):
            sem = 20261201 + s + 1000 * j; pe, ev, cl, Fc, Fe, hist, cf = entrenar(X, yd, s, sem, humo=bool(humo))
            lg = cf.pop('_logits'); LT.append(lg[0]); LS.append(lg[1])
            ph, C = V2.lectura_C(Fc, yd[cl], Fe); PE.append(pe); PH.append(ph); meta.append({'semilla': sem, 'historial': hist, **cf, 'C_hib': C})
            print(f'{moneda} TIA b{jb} semilla {sem} AUC red {TP.auc(yd[ev], pe):.4f} | AUC lectura C {TP.auc(yd[ev], ph):.4f} | {json.dumps(cf["tasas_eval"])}', flush=True)
        if humo: continue
        ens, hib = np.mean(PE, 0), np.mean(PH, 0)
        np.savez(f, ev=ev, ens=ens, hib=hib, PE=np.array(PE), PH=np.array(PH), LT=np.array(LT), LS=np.array(LS), meta=json.dumps(meta))   # LT logit total, LS logit del salto
        print(f'{moneda}#b{jb} TIA', json.dumps({'AUC_ENS': TP.auc(yd[ev], ens), 'AUC_HIB': TP.auc(yd[ev], hib), 'AUC_por_semilla_red': [TP.auc(yd[ev], p) for p in PE]}), flush=True)


def control():
    """(a) causalidad de la red: alterar las posiciones > p de la ventana no cambia los logits de las posiciones <= p (mascara, compuerta, media causal);
    (b) causalidad de la tuberia: alterar X en filas > t no cambia la prediccion de t; (c) en evaluacion la prediccion de una ventana no depende del
    resto del lote; (d) tasas de espigas por capa al inicio y tiempo de un lote de entrenamiento (BTC: datos de desarrollo)."""
    TP.recursos.limitar(); torch.set_num_threads(1)
    X, yd, Bq = DH2.entradas('BTC'); s = Bq[3]; torch.manual_seed(1); red = RedTIA(X.shape[1]); red.eval()
    idx = np.arange(s - 600, s - 600 + 32); xb = ventanas(X, idx)
    with torch.no_grad():
        l0 = red.todo(xb)[0]; dif = []
        for p in (0, 10, 31, 50, 62):
            x2 = xb.clone(); x2[:, p + 1:] += torch.randn_like(x2[:, p + 1:]) * 3.0; l2 = red.todo(x2)[0]
            dif.append(float((l2[:, :p + 1] - l0[:, :p + 1]).abs().max())); assert (l2[:, p + 1:] - l0[:, p + 1:]).abs().max() > 0, 'la alteracion no tuvo efecto'
        assert max(dif) == 0.0, f'FUGA dentro de la ventana: {dif}'
        X2 = X.copy(); t = int(idx[5]); X2[t + 1:] += 7.0
        assert float((red(ventanas(X2, [t])) - red(ventanas(X, [t]))).abs().max()) == 0.0, 'FUGA en la tuberia'
        solo = red(ventanas(X, [t])); lote = red(ventanas(X, idx))[5]; d_lote = float((solo - lote).abs().max())
        assert d_lote < 1e-5, f'la prediccion depende del lote: {d_lote}'
        red.diag = {}; red.todo(ventanas(X, np.arange(s - 3000, s - 1, 23))); tasas0 = {k: float(np.mean(v)) for k, v in red.diag.items()}; red.diag = None
    red.train(); q = np.arange(s - 2000, s - 2000 + BATCH); yb = torch.stack([torch.from_numpy(yd)[t - T_CTX + 1:t + 1] for t in q]); t0 = time.process_time()
    lo = perdida(red, ventanas(X, q), yb, 1.0, 1.0); lo.backward(); seg = time.process_time() - t0
    print('CONTROL OK', json.dumps({'causalidad_ventana_max_dif': max(dif), 'dependencia_del_lote': d_lote, 'tasas_al_inicio': tasas0, 'perdida_inicial': float(lo),
                                    'cpu_s_por_lote_de_64': seg, 'n_parametros': sum(p.numel() for p in red.parameters())}), flush=True)


def diag(salida, moneda='BTC', bloque='3'):
    """1 semilla completa en un bloque de DESARROLLO (BTC b3, ya usado): tasas de espigas por capa tras entrenar y tiempo por epoca. No usa ETH."""
    TP.recursos.limitar(); torch.set_num_threads(1); os.makedirs(salida, exist_ok=True)
    X, yd, Bq = DH2.entradas(moneda); s = Bq[int(bloque)]; sem = 20261201 + s
    pe, ev, cl, Fc, Fe, hist, cf = entrenar(X, yd, s, sem); lt, ls = cf.pop('_logits')
    ph, C = V2.lectura_C(Fc, yd[cl], Fe)
    res = {'moneda': moneda, 'bloque': int(bloque), 'semilla': sem, 'historial': hist, **cf, 'AUC_red_descriptivo': TP.auc(yd[ev], pe), 'AUC_HIB_descriptivo': TP.auc(yd[ev], ph), 'C_hib': C}
    json.dump(res, open(os.path.join(salida, f'diag_TIA_{moneda}_b{bloque}.json'), 'w'), indent=1); print('DIAG', json.dumps(res)[:3000], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'control': control()
    elif sys.argv[1] == 'diag': diag(*sys.argv[2:])
    else: main(*sys.argv[1:])
