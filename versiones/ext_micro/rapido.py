"""Neurona TS-LIF con bucle compilado (numba) y gradiente a mano: las MISMAS ecuaciones que red_ctx.memoria y red_n1.tslif, solo mas rapido. Comprobado contra autograd en pruebas_micro.py.
d = ad d + kd I - gd td sd ; sd = H(d - td) ; v = b v - c d + kv I - gs ts ss ; ss = H(v - ts). H'(x) = 1/(1 + x^2) (Escalon de la tesis)."""
import os, sys; sys.path[:0] = ["C:/tscmp/codigo/cloud", "C:/tscmp/codigo/web_monitor", "C:/tscmp/src"]
import tialif_2h                                                                         # importa recursos.py, que fija NUMBA_NUM_THREADS = 1
os.environ["NUMBA_NUM_THREADS"] = os.environ.get("HILOS", "4")
import numpy as np, numba as nb, torch


@nb.njit(parallel=True, cache=True)
def _ida(I, mp, ad, kd, gd, td, ts, b, c, kv, gs, D, V, Do, Vo, Sd, Ss):
    B, T, N = I.shape; im = np.float32(1./mp)
    for q in nb.prange(B):
        d = np.zeros(N, np.float32); v = np.zeros(N, np.float32); sd = np.zeros(N, np.float32); ss = np.zeros(N, np.float32); m = 0
        for t in range(T):
            for _ in range(mp):
                for n in range(N):
                    i = I[q, t, n]; dn = ad[n]*d[n] + kd[n]*i - gd[n]*td[n]*sd[n]; vn = b*v[n] - c*dn + kv*i - gs*ts[n]*ss[n]; sn = np.float32(dn - td[n] >= 0); un = np.float32(vn - ts[n] >= 0)
                    d[n] = dn; v[n] = vn; sd[n] = sn; ss[n] = un; D[q, m, n] = dn; V[q, m, n] = vn; Do[q, t, n] += dn*im; Vo[q, t, n] += vn*im; Sd[q, t, n] += sn*im; Ss[q, t, n] += un*im
                m += 1


@nb.njit(parallel=True, cache=True)
def _vuelta(D, V, T, mp, ad, kd, gd, td, ts, b, c, kv, gs, sep, gDo, gVo, gSd, gSs, gI, gtd, gts):
    B, M, N = D.shape; im = np.float32(1./mp); u = np.float32(1.); r = np.float32(0. if sep else 1.)
    for q in nb.prange(B):
        ld = np.zeros(N, np.float32); lv = np.zeros(N, np.float32); m = M - 1
        for t in range(T - 1, -1, -1):
            for _ in range(mp):
                for n in range(N):
                    xv = V[q, m, n] - ts[n]; xd = D[q, m, n] - td[n]; pv = u/(u + xv*xv); pd = u/(u + xd*xd)
                    ass = gSs[q, t, n]*im - r*gs*ts[n]*lv[n]; asd = gSd[q, t, n]*im - r*gd[n]*td[n]*ld[n]
                    lvn = gVo[q, t, n]*im + b*lv[n] + ass*pv; ldn = gDo[q, t, n]*im + ad[n]*ld[n] + asd*pd - c*lvn
                    gI[q, t, n] += kd[n]*ldn + kv*lvn; gtd[q, n] -= asd*pd; gts[q, n] -= ass*pv
                    if m > 0: gtd[q, n] -= ldn*gd[n]*np.float32(D[q, m-1, n] - td[n] >= 0); gts[q, n] -= lvn*gs*np.float32(V[q, m-1, n] - ts[n] >= 0)
                    ld[n] = ldn; lv[n] = lvn
                m -= 1


class _TSLIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, I, td, ts, ad, gd, mp, b, c, kv, gs, sep):
        f = np.float32; x = np.ascontiguousarray(I.detach().numpy()); B, T, N = x.shape; a = ad.numpy(); p = (a, 1 - a, gd.numpy(), td.detach().numpy().copy(), ts.detach().numpy().copy(), f(b), f(c), f(kv), f(gs))
        D, V = np.empty((B, T*mp, N), f), np.empty((B, T*mp, N), f); o = [np.zeros((B, T, N), f) for _ in range(4)]; _ida(x, mp, *p, D, V, *o); ctx.k = (D, V, T, mp, p, sep); return tuple(torch.from_numpy(y) for y in o)

    @staticmethod
    def backward(ctx, *g):
        D, V, T, mp, p, sep = ctx.k; B, _, N = D.shape; f = np.float32; g = [np.ascontiguousarray(y.numpy()) for y in g]; gI, gtd, gts = np.zeros((B, T, N), f), np.zeros((B, N), f), np.zeros((B, N), f)
        _vuelta(D, V, T, mp, *p, sep, *g, gI, gtd, gts); return torch.from_numpy(gI), torch.from_numpy(gtd.sum(0)), torch.from_numpy(gts.sum(0)), *([None]*8)


def tslif(I, td, ts, ad, gd, mp=1, b=.1, c=.3, kv=.9, gs=.2, sep=False):
    """I [B, T, N] -> medias por paso T de (potencial dendrita, potencial soma, espigas dendrita, espigas soma), [B, T, N]. td, ts, ad, gd: [N]. sep = reinicio sin gradiente (capas de red_n1)."""
    return _TSLIF.apply(I, td, ts, ad, gd, mp, b, c, kv, gs, sep)
