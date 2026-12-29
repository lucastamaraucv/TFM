"""R53/R54 (prerregistro 00_preregistro_r53_r54.md, sellado 19/12/2026 20:03:39). Archivo NUEVO: no edita brazos.py, variantes_r43.py ni ningun original.
R54: S1 y Sp1 = S y Sp (brazos.hacer_red) con el MISMO cambio que A1 en R43: entrada Linear(10->32) sobre los rasgos crudos en lugar de [sigmoide(x), sigmoide(-x)] -> Linear(20->32).
     La proyeccion nueva se crea AL FINAL (como A1): con la misma semilla, el resto de pesos coincide con S/Sp originales.
R53: AU = la red A (R43 A0) sin cambios de arquitectura; solo cambia la mascara temporal de AMBAS BCE (perdida_ultima)."""
import sys
sys.path[:0] = ['C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import torch
import torch.nn as nn
import torch.nn.functional as F
import brazos as BZ                      # aplica el mismo parche de proyectar_schur que usan las redes originales
import variantes_r43 as V43
import tialif_2h as T2
import tiafix_atencion as TA

VARIANTES = ('S1', 'Sp1', 'AU')
PARAMETROS = {'S0': 6710, 'Sp0': 10918, 'A0': 11382, 'A1': 11062, 'S1': 6390, 'Sp1': 10598, 'AU': 11382}


def exigir(cond, msg):
    if not cond: raise RuntimeError(msg)


class RedEntradaLineal(TA.RedTIAFix):
    """RedTIAFix.todo identica salvo s_in = x (entrada lineal, como A1). La atencion (nula o bloque denso) la pone hacer_red, igual que brazos.hacer_red."""
    def todo(self, x):
        B, T, C = x.shape
        s_in = x
        c0 = self.in_proj(s_in) + self.pe_scale * self.pos_enc[None, :T]
        if self.ln_enc is not None: c0 = self.ln_enc(c0)
        c_e = c0[..., None].expand(B, T, T2.DM, T2.TS)
        e_sd, e_ss, s0 = self.ts_embed(c_e)
        if self.qk == 'corriente': self.attn.qk_entrada = c_e
        at, cur_a, sch_a = self.attn(s0, self.diag)
        pool = s0.mean(-1).mean(-1); m = torch.tril(torch.ones(T, T, dtype=x.dtype))
        g = 0.02 + 0.98 * torch.diagonal(torch.sigmoid(self.W_ta1(F.relu(self.W_ta0(pool[:, None, :] * m[None])))), dim1=1, dim2=2)
        z = s0 + at * g[..., None, None]
        c1 = T2.lineal_t(self.w1, z); _, _, f1 = self.ts_ff1(c1); c2 = T2.lineal_t(self.w2, f1); _, _, f2 = self.ts_ff2(c2)
        r_sd, r_ss, out = self.ts_res(f2 + z)
        oa = out.mean(-1); cs = torch.cumsum(oa, 1); cs0 = torch.cat([torch.zeros_like(cs[:, :T2.KR]), cs[:, :-T2.KR]], 1)
        ok = (cs - cs0) / torch.clamp(torch.arange(1, T + 1), max=T2.KR).view(1, -1, 1).to(x.dtype)
        aa = at.mean(-1); la = self.readout_att(self.drop(aa))[..., 0]
        logit = self.readout(self.drop(ok))[..., 0] + la + self.readout_skip(x)[..., 0]
        cur = [c_e, s0] + cur_a + [c1, c2, f2 + z]
        sch = [self.ts_embed.schur()] + sch_a + [self.ts_ff1.schur(), self.ts_ff2.schur(), self.ts_res.schur()]
        return logit, la, torch.cat([ok[:, -1], aa[:, -1]], 1), cur, sch


def hacer_red(variante, T=32, C=10):
    exigir(variante in VARIANTES + ('S0', 'Sp0', 'A0', 'A1'), f'variante desconocida {variante}')
    if variante in ('A0', 'A1'): red = V43.hacer_red(variante, T=T, C=C)
    elif variante == 'AU': red = V43.hacer_red('A0', T=T, C=C)
    elif variante in ('S0', 'Sp0'): red = BZ.hacer_red(variante[:-1], T=T, C=C)
    else:                                                                # S1 / Sp1: mismo orden de creacion que brazos.hacer_red y la proyeccion nueva AL FINAL
        red = RedEntradaLineal(C, T=T, enc_ln=True)
        red.attn = BZ.SinAtencion() if variante == 'S1' else BZ.BloqueDensoPorPosicion()
        red.in_proj = nn.Linear(C, T2.DM); nn.init.zeros_(red.in_proj.bias)
    exigir(parametros(red) == PARAMETROS[variante], f'{variante}: parametros {parametros(red)} != {PARAMETROS[variante]}')
    return red


def parametros(red):
    return sum(p.numel() for p in red.parameters() if p.requires_grad)


def perdida_ultima(red, xb, yb, mb, wn, wp, con_atencion=True):
    """R53: h1min_tia.perdida_mascara con UN solo cambio: la mascara temporal de AMBAS BCE (principal y lectura de atencion) es solo la ultima posicion
    (w[:, :-1] = 0, w[:, -1] = mb[:, -1]). Pesos de clase, L_ATT, L2 (Schur), L3 (corrientes en todas las posiciones) y LPS (sobre todas las posiciones) sin cambios."""
    logit, la, _, cur, sch = red.todo(xb); T = logit.shape[1]
    w = torch.zeros_like(mb); w[:, -1] = mb[:, -1]
    ce = lambda z: ((-(wp * yb * F.logsigmoid(z) + wn * (1 - yb) * F.logsigmoid(-z))) * w).sum() / w.sum().clamp(min=1e-8)
    p = torch.sigmoid(logit); ps = torch.sqrt(torch.clamp((p - p.mean()).pow(2).mean(), min=1e-12))
    l_stab = torch.stack([v.pow(2).sum() for v in sch]).sum(); l_cur = torch.stack([torch.relu(c.abs() - T2.CMAX).pow(2).sum() for c in cur]).sum()
    l_att = T2.L_ATT * ce(la) if con_atencion else 0.0
    return ce(logit) + l_att + T2.L2 * l_stab + T2.L3 * l_cur + T2.LPS * torch.relu(T2.MIN_PS - ps).pow(2)
