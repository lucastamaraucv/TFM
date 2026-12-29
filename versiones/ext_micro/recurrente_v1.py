"""Capa TS-LIF recurrente con fuga modulada por el contexto (un paso por tramo real). Bucle compilado y gradiente a mano, comprobado contra autograd.
I_j = Ix_j + U s_{j-1} ; G_j = Gx_j + Ug s_{j-1} ; a_j = sigma(l0 + G_j)  [fuga de la dendrita: cuanto recuerda] ; s = [sd, ss] en {0, 1}
d_j = a_j d_{j-1} + (1 - a_j)(I_j - 0,5 td sd_{j-1}) ; sd = H(d - td) ; v_j = 0,1 v_{j-1} - 0,3 d_j + 0,9 I_j - 0,2 ts ss_{j-1} ; ss = H(v - ts). Con Gx = Ug = U = 0 es exactamente la neurona de CTX/CS a un paso por tramo."""
import rapido
import numpy as np, numba as nb, torch


@nb.njit(parallel=True, fastmath=True, cache=True)
def _ida(Ix, Gx, U, Ug, l0, td, ts, D, V, A, Sd, Ss, IT):
    B, T, N = Ix.shape
    for b in nb.prange(B):
        for t in range(T):
            for n in range(N):
                i = Ix[b, t, n]; g = Gx[b, t, n]; dp = np.float32(0.); vp = np.float32(0.); sd = np.float32(0.); ss = np.float32(0.)
                if t > 0:
                    for k in range(N): i += U[n, k]*Sd[b, t-1, k] + U[n, N + k]*Ss[b, t-1, k]
                    for k in range(N): g += Ug[n, k]*Sd[b, t-1, k] + Ug[n, N + k]*Ss[b, t-1, k]
                    dp = D[b, t-1, n]; vp = V[b, t-1, n]; sd = Sd[b, t-1, n]; ss = Ss[b, t-1, n]
                a = np.float32(1.)/(np.float32(1.) + np.exp(-(l0[n] + g))); d = a*dp + (1 - a)*(i - np.float32(.5)*td[n]*sd); v = np.float32(.1)*vp - np.float32(.3)*d + np.float32(.9)*i - np.float32(.2)*ts[n]*ss
                D[b, t, n] = d; V[b, t, n] = v; A[b, t, n] = a; IT[b, t, n] = i; Sd[b, t, n] = 1. if d >= td[n] else 0.; Ss[b, t, n] = 1. if v >= ts[n] else 0.


@nb.njit(parallel=True, fastmath=True, cache=True)
def _vuelta(D, V, A, Sd, Ss, IT, U, Ug, td, ts, gD, gV, gSd, gSs, nc, gI, gG, gU, gUg, gtd, gts):
    B, T, N = D.shape; h = np.float32(.5)
    for p in nb.prange(nc):
        for b in range(p*B//nc, (p + 1)*B//nc):
            ld = np.zeros(N, np.float32); lv = np.zeros(N, np.float32); rd = np.zeros(N, np.float32); rs = np.zeros(N, np.float32)
            for t in range(T - 1, -1, -1):
                for n in range(N):
                    asd = gSd[b, t, n] + rd[n]; ass = gSs[b, t, n] + rs[n] - np.float32(.2)*ts[n]*lv[n]; a1 = np.float32(0.)
                    if t < T - 1: a1 = A[b, t+1, n]; asd -= (1 - a1)*h*td[n]*ld[n]
                    xv = V[b, t, n] - ts[n]; xd = D[b, t, n] - td[n]; pv = 1/(1 + xv*xv); pd = 1/(1 + xd*xd); lvn = gV[b, t, n] + np.float32(.1)*lv[n] + ass*pv; ldn = gD[b, t, n] + a1*ld[n] + asd*pd - np.float32(.3)*lvn; a = A[b, t, n]; i = IT[b, t, n]; gtd[p, n] -= asd*pd; gts[p, n] -= ass*pv; dp = np.float32(0.); sp = np.float32(0.)
                    if t > 0: dp = D[b, t-1, n]; sp = Sd[b, t-1, n]; gtd[p, n] -= ldn*(1 - a)*h*sp; gts[p, n] -= lvn*np.float32(.2)*Ss[b, t-1, n]
                    ld[n] = ldn; lv[n] = lvn; gI[b, t, n] = (1 - a)*ldn + np.float32(.9)*lvn; gG[b, t, n] = ldn*a*(1 - a)*(dp - i + h*td[n]*sp)
                if t > 0:
                    rd[:] = 0; rs[:] = 0
                    for n in range(N):
                        x = gI[b, t, n]; y = gG[b, t, n]
                        for k in range(N): rd[k] += x*U[n, k] + y*Ug[n, k]; gU[p, n, k] += x*Sd[b, t-1, k]; gUg[p, n, k] += y*Sd[b, t-1, k]
                        for k in range(N): rs[k] += x*U[n, N + k] + y*Ug[n, N + k]; gU[p, n, N + k] += x*Ss[b, t-1, k]; gUg[p, n, N + k] += y*Ss[b, t-1, k]


class _R(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Ix, Gx, U, Ug, l0, td, ts):
        f = np.float32; e = [np.ascontiguousarray(v.detach().numpy()).copy() if v.ndim < 3 else np.ascontiguousarray(v.detach().numpy()) for v in (Ix, Gx, U, Ug, l0, td, ts)]; o = [np.zeros(e[0].shape, f) for _ in range(6)]; D, V, A, Sd, Ss, IT = o; _ida(*e, D, V, A, Sd, Ss, IT); ctx.k = (e, o); return tuple(torch.from_numpy(v) for v in (D, V, Sd, Ss, A))
    @staticmethod
    def backward(ctx, gD, gV, gSd, gSs, gA):
        (Ix, Gx, U, Ug, l0, td, ts), (D, V, A, Sd, Ss, IT) = ctx.k; f = np.float32; nc = nb.get_num_threads(); g = [np.ascontiguousarray(v.numpy()) for v in (gD, gV, gSd, gSs)]; gI, gG = np.empty(D.shape, f), np.empty(D.shape, f); a = [np.zeros((nc, *v.shape), f) for v in (U, Ug, td, ts)]
        _vuelta(D, V, A, Sd, Ss, IT, U, Ug, td, ts, *g, nc, gI, gG, *a); s = [torch.from_numpy(v.sum(0)) for v in a]; return torch.from_numpy(gI), torch.from_numpy(gG), s[0], s[1], torch.from_numpy(gG.sum((0, 1))), s[2], s[3]


def rtslif(Ix, Gx, U, Ug, l0, td, ts): return _R.apply(Ix, Gx, U, Ug, l0, td, ts)      # -> D, V, Sd, Ss, A (A solo para auditar: sin gradiente propio)


if __name__ == '__main__':
    import time, tialif_2h as T2; H = T2.Escalon.apply; torch.manual_seed(0); B, T, N = 64, 32, 24; rq = lambda *s, e=1.: (torch.randn(*s)*e).requires_grad_(); e = [rq(B, T, N), rq(B, T, N, e=.5), rq(N, 2*N, e=.1), rq(N, 2*N, e=.05), rq(N), torch.full((N,), .14, requires_grad=True), torch.full((N,), .26, requires_grad=True)]; w = [torch.randn(B, T, N) for _ in range(4)]
    o = rtslif(*e); G1 = torch.autograd.grad(sum((u*v).sum() for u, v in zip(o, w)), e); Ix, Gx, U, Ug, l0, td, ts = e; d = v = sd = ss = torch.zeros(B, N); R = [[] for _ in range(4)]
    for t in range(T): s = torch.cat([sd, ss], -1); i = Ix[:, t] + s @ U.t(); a = torch.sigmoid(l0 + Gx[:, t] + s @ Ug.t()); d = a*d + (1 - a)*(i - .5*td*sd); sd = H(d - td); v = .1*v - .3*d + .9*i - .2*ts*ss; ss = H(v - ts); [R[j].append(x) for j, x in enumerate((d, v, sd, ss))]
    R = [torch.stack(r, 1) for r in R]; G2 = torch.autograd.grad(sum((u*v).sum() for u, v in zip(R, w)), e); print('salidas', [float((p - q).abs().max()) for p, q in zip(o, R)], 'gradientes', [f'{float((p - q).abs().max()/q.abs().max()):.1e}' for p, q in zip(G1, G2)])
    N = 64; e = [torch.randn(512, 32, N, requires_grad=True), torch.zeros(512, 32, N, requires_grad=True), rq(N, 2*N, e=.1), rq(N, 2*N, e=.05), rq(N), torch.full((N,), .14, requires_grad=True), torch.full((N,), .26, requires_grad=True)]
    for r in range(9):
        if r == 1: t0 = time.time()
        sum(x.sum() for x in rtslif(*e)[:4]).backward()
    print(round((time.time() - t0)/8*1000), 'ms por lote de 512 con 64 neuronas')
