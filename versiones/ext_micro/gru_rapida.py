"""GRU identica a torch.nn.GRU (mismas ecuaciones, mismos nombres y formas de pesos), con bucle compilado y gradiente a mano; devuelve solo el ultimo estado. Comprobada contra torch."""
import rapido                                                                            # fija los hilos de numba
import numpy as np, numba as nb, torch, torch.nn as nn


@nb.njit(parallel=True, fastmath=True, cache=True)
def _ida(X, Wi, Wh, bi, bh, H, G, hf):
    """G [B, T, 4h]: r, z, n, q. H [B, T+1, h]."""
    B, T, C = X.shape; h = bi.shape[0]//3
    for b in nb.prange(B):
        for t in range(T):
            for k in range(h):
                ar = bi[k] + bh[k]; az = bi[h + k] + bh[h + k]; an = bi[2*h + k]; aq = bh[2*h + k]
                for c in range(C): v = X[b, t, c]; ar += Wi[k, c]*v; az += Wi[h + k, c]*v; an += Wi[2*h + k, c]*v
                for c in range(h): v = H[b, t, c]; ar += Wh[k, c]*v; az += Wh[h + k, c]*v; aq += Wh[2*h + k, c]*v
                r = 1/(1 + np.exp(-ar)); z = 1/(1 + np.exp(-az)); n = np.tanh(an + r*aq); G[b, t, k] = r; G[b, t, h + k] = z; G[b, t, 2*h + k] = n; G[b, t, 3*h + k] = aq; H[b, t + 1, k] = (1 - z)*n + z*H[b, t, k]
        for k in range(h): hf[b, k] = H[b, T, k]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _vuelta(X, Wi, Wh, H, G, gh, nc, gWi, gWh, gbi, gbh):
    B, T, C = X.shape; h = gh.shape[1]
    for p in nb.prange(nc):
        d = np.empty(h, np.float32); e = np.empty(h, np.float32); D = np.empty((3, h), np.float32)
        for b in range(p*B//nc, (p + 1)*B//nc):
            d[:] = gh[b]
            for t in range(T - 1, -1, -1):
                for k in range(h):
                    r = G[b, t, k]; z = G[b, t, h + k]; n = G[b, t, 2*h + k]; q = G[b, t, 3*h + k]; dn = d[k]*(1 - z)*(1 - n*n); D[0, k] = dn*q*r*(1 - r); D[1, k] = d[k]*(H[b, t, k] - n)*z*(1 - z); D[2, k] = dn; e[k] = d[k]*z
                for g in range(3):
                    for k in range(h):
                        a = D[g, k]; ah = a*G[b, t, k] if g == 2 else a; f = g*h + k; gbi[p, f] += a; gbh[p, f] += ah
                        for c in range(C): gWi[p, f, c] += a*X[b, t, c]
                        for c in range(h): gWh[p, f, c] += ah*H[b, t, c]; e[c] += ah*Wh[f, c]
                d[:] = e


class _GRU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, Wi, Wh, bi, bh):
        f = np.float32; a = [np.ascontiguousarray(v.detach().numpy()) for v in (X, Wi, Wh, bi, bh)]; B, T, _ = a[0].shape; h = len(a[3])//3; H, G, hf = np.zeros((B, T + 1, h), f), np.empty((B, T, 4*h), f), np.empty((B, h), f); _ida(*a, H, G, hf); ctx.k = (a, H, G); return torch.from_numpy(hf)
    @staticmethod
    def backward(ctx, g):
        a, H, G = ctx.k; X, Wi, Wh, bi, bh = a; nc = nb.get_num_threads(); f = np.float32; o = [np.zeros((nc, *v.shape), f) for v in (Wi, Wh, bi, bh)]; _vuelta(X, Wi, Wh, H, G, np.ascontiguousarray(g.numpy()), nc, *o); return (None, *(torch.from_numpy(v.sum(0)) for v in o))


class GRUr(nn.GRU):
    """Mismos parametros e inicio que nn.GRU(batch_first=True); la entrada no recibe gradiente (son datos)."""
    def forward(self, X): return _GRU.apply(X, self.weight_ih_l0, self.weight_hh_l0, self.bias_ih_l0, self.bias_hh_l0)


if __name__ == '__main__':
    import time; torch.set_num_threads(4); torch.manual_seed(0); a = nn.GRU(14, 80, batch_first=True); b = GRUr(14, 80, batch_first=True); b.load_state_dict(a.state_dict()); x = torch.randn(512, 32, 14); w = torch.randn(512, 80); (a(x)[0][:, -1]*w).sum().backward(); (b(x)*w).sum().backward()
    print('salida', float((a(x)[0][:, -1] - b(x)).abs().max()), 'gradientes', [float((p.grad - q.grad).abs().max()/p.grad.abs().max()) for p, q in zip(a.parameters(), b.parameters())])
    t = time.time()
    for _ in range(10): b.zero_grad(); (b(x)*w).sum().backward()
    print('rapida', round((time.time() - t)/10*1000), 'ms')
