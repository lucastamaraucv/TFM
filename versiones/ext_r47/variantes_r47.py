"""R47 (18/12/2026): red A3 = la red A (R43 A0) con la lectura temporal de las ultimas KR=10 posiciones PONDERADA con 10 pesos aprendidos (softmax) en vez de promedio uniforme. +10 parametros (11 392).
Archivo NUEVO: no edita variantes_r43.py ni ningun original. El parametro nuevo se crea AL FINAL (el resto de pesos coincide con A0 con la misma semilla). Con los 10 logits en 0 la lectura es IDENTICA a la de A0
(promedio uniforme sobre las posiciones disponibles, tambien en las primeras posiciones de la ventana, donde hay menos de 10). Los pesos se normalizan con softmax SOLO sobre las posiciones validas."""
import sys
sys.path[:0] = ['C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import torch
import torch.nn as nn
import torch.nn.functional as F
import variantes_r43 as V43
import tialif_2h as T2
import tiafix_atencion as TA

VARIANTES = ('A3',)
PARAMETROS = {'A0': 11382, 'A3': 11392}


def exigir(cond, msg):
    if not cond: raise RuntimeError(msg)


class RedA3(V43.RedR43):
    def __init__(self, C=10, T=32):
        super().__init__('A0', C=C, T=T)
        exigir(T2.KR == 10, 'KR distinto de 10')
        self.w_lect = nn.Parameter(torch.zeros(T2.KR))                    # logits de los 10 pesos de lectura (indice i = i posiciones atras: 0 = la ultima); creado AL FINAL

    def todo(self, x):
        B, T, C = x.shape
        s_in = torch.cat([torch.sigmoid(x), torch.sigmoid(-x)], -1)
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
        oa = out.mean(-1)                                                  # (B, T, DM)
        K = self.w_lect.shape[0]
        pad = torch.cat([torch.zeros(B, K - 1, oa.shape[-1], dtype=oa.dtype), oa], 1)               # (B, T+K-1, DM)
        desp = torch.stack([pad[:, K - 1 - i: K - 1 - i + T] for i in range(K)], 2)                  # (B, T, K, DM): desp[:, t, i] = oa[:, t - i] (cero si t - i < 0)
        idx = torch.arange(T)[:, None] - torch.arange(K)[None, :]                                    # (T, K): posicion t - i
        valido = idx >= 0
        logit_w = self.w_lect[None, :].expand(T, K).masked_fill(~valido, float('-inf'))
        alfa = torch.softmax(logit_w, -1)                                                            # (T, K), suma 1 sobre las posiciones validas
        ok = (alfa[None, :, :, None] * desp).sum(2)                                                  # (B, T, DM)
        aa = at.mean(-1); la = self.readout_att(self.drop(aa))[..., 0]
        logit = self.readout(self.drop(ok))[..., 0] + la + self.readout_skip(x)[..., 0]
        cur = [c_e, s0] + cur_a + [c1, c2, f2 + z]
        sch = [self.ts_embed.schur()] + sch_a + [self.ts_ff1.schur(), self.ts_ff2.schur(), self.ts_res.schur()]
        return logit, la, torch.cat([ok[:, -1], aa[:, -1]], 1), cur, sch


def hacer_red(variante, T=32, C=10):
    exigir(variante in VARIANTES + ('A0',), f'variante desconocida {variante}')
    red = RedA3(C=C, T=T) if variante == 'A3' else V43.hacer_red('A0', T=T, C=C)
    exigir(parametros(red) == PARAMETROS[variante], f'{variante}: parametros {parametros(red)} != {PARAMETROS[variante]}')
    exigir(red.attn.H == 4 and red.attn.dk == 8, f'{variante}: cabezas {red.attn.H} dk {red.attn.dk}')
    return red


def parametros(red):
    return V43.parametros(red)


def pesos_lectura(red):
    """Los 10 pesos aprendidos (softmax de los logits sobre las 10 posiciones; indice 0 = ultima posicion)."""
    return torch.softmax(red.w_lect.detach(), -1).tolist()
