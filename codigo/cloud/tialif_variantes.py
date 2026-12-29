"""Variantes MATEMATICAS de la atencion de TIA-LIF, sintetizadas de los articulos del super indice (plans/PLAN_VARIANTES_ATENCION_TIALIF.md), para probarlas
PRIMERO en tareas sinteticas (tialif_variantes_sinteticas.py) y solo despues, si alguna lo justifica y con pre-registro, en datos reales.
NO modifica tialif_2h.py (congelado para ETH). Con la configuracion M0 reproduce AtencionTIA EXACTAMENTE (se comprueba en control()).
  M0 = TIA-2H tal cual (control).
  M1 = M0 con gradiente vivo en delta y alpha1_att (D1-D2; revisión r175: restriccion como PROYECCION tras el paso del optimizador, no clamp en el forward);
       delta_max = 2/48 (>= un salto de cuantizacion de la similitud; con 0,010 < 1/48 solo ganan los empates exactos). revisión r176: subir delta_max CAMBIA la
       dinamica (no es solo reparar el gradiente).
  M2 = M1 + similitud CONTINUA sobre el potencial de membrana de Q y K (atencion HIBRIDA basada en membrana, r176) (MA-SNN: atencion sobre la membrana; Spikformer VSA) escalada por 1/sqrt(dk)
       (Vaswani nota 4) en lugar del conteo de coincidencias de espigas / 48 (cuantizado: 4,3 valores distintos por fila).
  M3 = M2 con softmax de temperatura aprendible (Vaswani ec. 1) en lugar del ganador-se-lo-lleva de 6 rondas; los valores siguen siendo espigas de V
       (Spikformer ec. 14-15: V en forma de espiga) y la salida pasa por TS-LIF.
  M4 = M1 + LayerNorm por posicion de las corrientes de Q/K/V (normalizacion causal por posicion, NO una replica de la BN, r176; inspirada en la BN de Spikformer ec. 14 y STSA ec. 8-10; BN mezclaria posiciones)."""
import math, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import tialif_2h as T2
import torch, torch.nn as nn, torch.nn.functional as F

VARIANTES = {'M0': dict(sim='espigas', pesos='wta', param='clamp', ln=False), 'M1': dict(sim='espigas', pesos='wta', param='proy', ln=False),
             'M2': dict(sim='membrana', pesos='wta', param='proy', ln=False), 'M3': dict(sim='membrana', pesos='softmax', param='proy', ln=False),
             'M4': dict(sim='espigas', pesos='wta', param='proy', ln=True)}
DMAX = 2.0 / 48


def tslif_v(mod, c):
    """Igual que T2.TSLIF.forward (lineas 69-78) y ademas devuelve los potenciales de dendrita y soma [.., Ts]."""
    shp = ((1, mod.nh) + (1,) * (c.dim() - 3)) if mod.nh > 1 else (1,) * (c.dim() - 1)
    a1, a2, b1, b2, g1, g2, vts, k, vtd = (p.view(shp) for p in mod.params())
    vd = vs = sd = ss = torch.zeros_like(c[..., 0]); SD, SS, SM, VD, VS = [], [], [], [], []
    for t in range(c.shape[-1]):
        ct = c[..., t]
        vd = a1 * vd + b1 * vs + (1 - a1) * ct - g1 * vtd * sd; sd = T2.Escalon.apply(vd - vtd)
        vs = a2 * vs + b2 * vd + (1 - a2) * ct - g2 * vts * ss; ss = T2.Escalon.apply(vs - vts)
        SD.append(sd); SS.append(ss); SM.append(k * sd + (1 - k) * ss); VD.append(vd); VS.append(vs)
    return tuple(torch.stack(v, -1) for v in (SD, SS, SM, VD, VS))


class AtencionVar(T2.AtencionTIA):
    def __init__(self, nombre, T=T2.T_CTX):
        super().__init__(T=T); self.nombre, self.cfg = nombre, VARIANTES[nombre]; H, dk = self.H, self.dk
        self.p_tau = nn.Parameter(torch.zeros(H))                                                    # M3: tau = softplus(p) + 0,05 (inicio 0,743)
        if self.cfg['ln']: self.ln = nn.ModuleList(nn.LayerNorm(dk) for _ in range(3))
        self.guardar, self.a_guardada = False, None
    def proyectar(self):
        if self.cfg['param'] != 'proy': return
        with torch.no_grad():
            self.p_alpha1_att.clamp_(max=0.0); self.delta_d.clamp_(1e-4, DMAX); self.delta_s.clamp_(1e-4, DMAX)
    def forward(self, s, diag=None):
        cfg = self.cfg; B, T, D, Ts = s.shape; H, dk = self.H, self.dk
        cv = torch.tril(torch.ones(T, T, dtype=s.dtype))[None, None]
        proy = lambda capas: torch.stack([T2.lineal_t(l, s) for l in capas], 1)
        c_q, c_k, c_v = proy(self.w_q), proy(self.w_k), proy(self.w_v)
        if cfg['ln']: c_q, c_k, c_v = (ln(c.transpose(-1, -2)).transpose(-1, -2) for ln, c in zip(self.ln, (c_q, c_k, c_v)))   # normaliza las dk de cada posicion y micro-paso
        q_sd, q_ss, _, q_vd, q_vs = tslif_v(self.ts_q, c_q); k_sd, k_ss, _, k_vd, k_vs = tslif_v(self.ts_k, c_k); v_sd, v_ss, _ = self.ts_v(c_v)
        om = torch.sigmoid(self.p_omega)[None, :, None, None]
        if cfg['sim'] == 'espigas':
            sim = (om * torch.einsum('bhikt,bhjkt->bhij', q_sd, k_sd) + (1 - om) * torch.einsum('bhikt,bhjkt->bhij', q_ss, k_ss)) / (dk * Ts)
        else:
            sim = (om * torch.einsum('bhik,bhjk->bhij', q_vd.mean(-1), k_vd.mean(-1)) + (1 - om) * torch.einsum('bhik,bhjk->bhij', q_vs.mean(-1), k_vs.mean(-1))) / math.sqrt(dk)
        idx = torch.arange(T); rel = (idx[:, None] - idx[None, :]).clamp(-self.R, self.R) + self.R
        score = sim + self.rpb[:, rel][None] + torch.where(cv > 0, 0.0, -1e9)
        b4 = lambda v: v[None, :, None, None]
        if cfg['pesos'] == 'wta':
            if cfg['param'] == 'clamp':
                a1 = b4(torch.sigmoid(self.p_alpha1_att.clamp(max=0.0))); dd, ds = b4(self.delta_d.clamp(1e-4, 0.010)), b4(self.delta_s.clamp(1e-4, 0.010))
            else:                                                                                     # sin clamp en el forward: proyectar() tras cada paso
                a1 = b4(torch.sigmoid(self.p_alpha1_att)); dd, ds = b4(self.delta_d), b4(self.delta_s)
            a2, b1, b2 = b4(torch.sigmoid(self.p_alpha2_att)), b4(self.beta1_att), b4(self.beta2_att)
            g1, g2, vt, ka = b4(F.softplus(self.p_gamma1_att)), b4(F.softplus(self.p_gamma2_att)), b4(F.softplus(self.p_vth_att) + 1e-3), b4(torch.sigmoid(self.p_kappa_att))
            ud = us = sd = ss = acc = torch.zeros_like(score)
            for _ in range(self.A):
                ud = a1 * ud + b1 * us + (1 - a1) * score - g1 * vt * sd; tau_d = (T2.MaxLSE.apply(ud) - dd).clamp(max=1.5); sd = T2.Escalon.apply(ud - tau_d) * cv
                us = a2 * us + b2 * ud + (1 - a2) * score - g2 * vt * ss; tau_s = (T2.MaxLSE.apply(us) - ds).clamp(max=1.5); ss = T2.Escalon.apply(us - tau_s) * cv
                acc = acc + ka * sd + (1 - ka) * ss; ud = ud - g1 * vt * sd; us = us - g2 * vt * ss
            acc = acc * cv; a = (acc / acc.sum(-1, keepdim=True).clamp(min=1e-8)).clamp(0.0, T2.CMAX)
        else:
            tau = b4(F.softplus(self.p_tau) + 0.05); a = torch.softmax(score / tau, -1) * cv; acc = a
        if self.guardar: self.a_guardada = a.detach()
        ko = torch.sigmoid(self.p_kappa_out)[None, :, None, None, None]
        c_out = ko * torch.einsum('bhij,bhjkt->bhikt', a, v_sd) + (1 - ko) * torch.einsum('bhij,bhjkt->bhikt', a, v_ss)
        _, _, o_h = self.ts_out(c_out); multi = o_h.permute(0, 2, 1, 3, 4).reshape(B, T, H * dk, Ts)
        c_o = T2.lineal_t(self.w_o, multi); _, _, o = self.ts_o(c_o)
        if diag is not None:
            for nom, x in (('q_sd', q_sd), ('q_ss', q_ss), ('k_sd', k_sd), ('k_ss', k_ss), ('v_sd', v_sd), ('v_ss', v_ss), ('att_out_h', o_h), ('wo', o)): diag.setdefault(nom, []).append(float(x.mean()))
            diag.setdefault('att_max_fila', []).append(float(a.max(-1).values.mean())); diag.setdefault('att_filas_activas', []).append(float((acc.sum(-1) > 0).float().mean()))
        return o, [c_q, c_k, c_v, c_out, c_o], [self.ts_q.schur(), self.ts_k.schur(), self.ts_v.schur(), self.ts_out.schur(), self.ts_o.schur(), self.schur_att()[0]]


def red_variante(nombre, C, T=T2.T_CTX):
    """RedTIA identica salvo la atencion; mismo inicio de la atencion que TIA-2H (AtencionVar llama al __init__ original)."""
    red = T2.RedTIA(C, T=T); red.attn = AtencionVar(nombre, T=T); return red


def control():
    """M0 == AtencionTIA (mismos pesos, salida identica) y tslif_v == TSLIF.forward en las espigas."""
    torch.manual_seed(0); ref = T2.AtencionTIA(T=32); var = AtencionVar('M0', T=32); faltan = var.load_state_dict(ref.state_dict(), strict=False)
    s = (torch.rand(4, 32, T2.DM, T2.TS) < 0.3).float()
    with torch.no_grad(): o_r, o_v = ref(s)[0], var(s)[0]
    print('M0 == AtencionTIA:', bool(torch.equal(o_r, o_v)), '| parametros nuevos:', faltan.missing_keys)
    c = torch.randn(4, 4, 32, 8, 6); a, b = ref.ts_q(c), tslif_v(ref.ts_q, c)
    print('tslif_v == TSLIF.forward:', all(torch.equal(x, y) for x, y in zip(a, b[:3])))
    for nom in VARIANTES:
        torch.manual_seed(1); m = AtencionVar(nom, T=32); o = m(s)[0]; (o * torch.randn_like(o)).sum().backward()
        cero = [n for n in ('delta_d', 'delta_s', 'p_alpha1_att', 'p_tau', 'rpb', 'p_omega') if getattr(m, n).grad is None or float(getattr(m, n).grad.abs().sum()) == 0]
        print(nom, 'tasa de salida %.3f' % float(o.mean()), '| gradiente exactamente 0 en:', cero)


if __name__ == '__main__':
    control()
