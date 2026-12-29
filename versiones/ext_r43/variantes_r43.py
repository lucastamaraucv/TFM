"""R43 (17/12/2026): variantes de la red con atencion A, de a UN cambio cada una. Archivo NUEVO: no edita tiafix_atencion.py, tialif_2h.py ni brazos.py.
A0 = A original (misma construccion que tia1s_modelo.hacer_red); A1 = entrada lineal 10->32 sin sigmoides; A2 = lectura de la ultima posicion (KR=1); A7 = memoria recurrente con compuerta de olvido sobre la salida del bloque residual."""
import sys
sys.path[:0] = ['C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import torch
import torch.nn as nn
import torch.nn.functional as F
import brazos as BZ                      # aplica el mismo parche de proyectar_schur que usan las redes A originales
import tialif_2h as T2
import tiafix_atencion as TA

VARIANTES = ('A0', 'A1', 'A2', 'A7')


class RedR43(TA.RedTIAFix):
    def __init__(self, variante, C=10, T=32):
        assert variante in VARIANTES
        super().__init__(C, T=T, enc_ln=True)
        self.attn = TA.AtencionFix(TA.CFG['F2'], T=T)                # mismo orden de creacion que tia1s_modelo.hacer_red -> mismos pesos que A0
        self.variante = variante
        self.kr = 1 if variante == 'A2' else T2.KR
        if variante == 'A1':
            self.in_proj = nn.Linear(C, T2.DM); nn.init.zeros_(self.in_proj.bias)          # se crea AL FINAL: el resto de pesos coincide con A0
        if variante == 'A7':
            self.gate_f = nn.Linear(T2.DM, T2.DM); nn.init.zeros_(self.gate_f.bias)

    def todo(self, x):
        B, T, C = x.shape; v = self.variante
        s_in = x if v == 'A1' else torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)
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
        oa = out.mean(-1)
        if v == 'A7':                                                # m_t = f_t * m_{t-1} + (1 - f_t) * h_t ; f_t = sigmoide(W h_t + b); m_0 = 0 en cada ventana
            f = torch.sigmoid(self.gate_f(oa)); mem, ms = torch.zeros_like(oa[:, 0]), []
            for t in range(T):
                mem = f[:, t] * mem + (1 - f[:, t]) * oa[:, t]; ms.append(mem)
            oa = torch.stack(ms, 1)
        KR = self.kr
        cs = torch.cumsum(oa, 1); cs0 = torch.cat([torch.zeros_like(cs[:, :KR]), cs[:, :-KR]], 1)
        ok = (cs - cs0) / torch.clamp(torch.arange(1, T + 1), max=KR).view(1, -1, 1).to(x.dtype)
        aa = at.mean(-1); la = self.readout_att(self.drop(aa))[..., 0]
        logit = self.readout(self.drop(ok))[..., 0] + la + self.readout_skip(x)[..., 0]
        cur = [c_e, s0] + cur_a + [c1, c2, f2 + z]
        sch = [self.ts_embed.schur()] + sch_a + [self.ts_ff1.schur(), self.ts_ff2.schur(), self.ts_res.schur()]
        return logit, la, torch.cat([ok[:, -1], aa[:, -1]], 1), cur, sch


def hacer_red(variante, T=32, C=10):
    return RedR43(variante, C=C, T=T)


def parametros(red):
    return sum(p.numel() for p in red.parameters() if p.requires_grad)
