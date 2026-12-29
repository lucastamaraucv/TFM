"""Base TS-LIF DEL ARTICULO (Feng et al., ICLR 2025): la red TS-GRU de su codigo oficial (SeqSNN/network/snn/spikegru.py, SNNGRU2d; neurona TSLIFNode de TSLIF.py), con los mismos datos que RG.
Igual que el codigo oficial: codificador Conv(1x3) + BN + espiga; celda con r, z, n en espigas; estado h = 0 en cada paso (asi esta en su codigo: la memoria esta solo en la membrana TS-LIF); neurona de dos compartimentos con sus valores iniciales
(0,8 0,2 0,3 0,7; acoplamientos 0,8 y 0,1; reinicio 0,5 y 1; umbral 1); alfa_s y alfa_l por neurona; 128 neuronas, 1 capa; cada canal por separado con pesos compartidos; salida = Linear(128 x canales, 1), su via de clasificacion; gradiente sustituto atan(2).
Diferencias declaradas: (1) dos TS-GRU, una por escala (21 canales de 1 s y 14 de 100 ms), como en la GRU rival; (2) la BN usa la media y la covarianza de 2 048 ventanas de entrenamiento en vez de las de cada lote; (3) los pesos de linear_hh se omiten porque multiplican a h = 0 (sus sesgos si estan);
(4) receta de entrenamiento comun a todas nuestras redes. Bucle compilado con gradiente a mano, comprobado contra autograd."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, math; sys.path[:0] = ['C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import rapido, numpy as np, numba as nb, torch, torch.nn as nn
F4, PI2 = np.float32, np.float32(math.pi**2)


@nb.njit(fastmath=True, cache=True)
def _seq(x, A, c, WT, b, d, S1, S2, U, E, P1, P2, Q1, Q2, R, Z, N, HH):
    """Una secuencia x [T]. Guarda lo que necesita la vuelta."""
    T, H = len(x), len(c); u, z0 = F4(1), F4(0); d0, d1, d2, d3, kk, yy, gam = d; v1 = np.zeros(H, F4); v2 = np.zeros(H, F4)
    for t in range(T):
        xa = x[t-1] if t > 0 else z0; xb = x[t]; xc = x[t+1] if t < T - 1 else z0; y = U[t]
        for h in range(3*H): y[h] = b[h]
        for h in range(H): E[t, h] = A[h, 0]*xa + A[h, 1]*xb + A[h, 2]*xc + c[h] - u
        for k in range(H):
            if E[t, k] >= 0:
                w = WT[k]
                for h in range(3*H): y[h] += w[h]
        for h in range(H):
            r = u if y[h] >= 0 else z0; z = u if y[H+h] >= 0 else z0; y[2*H+h] += r*b[3*H+h]; n = u if y[2*H+h] >= 0 else z0; i = (u - z)*n
            Q1[t, h] = v1[h]; Q2[t, h] = v2[h]; p1 = d0*v1[h] + d1*i - yy*v2[h]; p2 = d2*v2[h] + d3*i - kk*p1; sl = u if p1 >= u else z0; ss = u if p2 >= u else z0
            v1[h] = p1 - gam*sl; v2[h] = p2 - ss; P1[t, h] = p1; P2[t, h] = p2; R[t, h] = r; Z[t, h] = z; N[t, h] = n; HH[t, h] = i; S1[h] = sl; S2[h] = ss


@nb.njit(parallel=True, cache=True)
def _ida(X, A, c, WT, b, d, S1, S2):
    M, T = X.shape; H = len(c); nc = nb.get_num_threads(); ac = np.zeros((nc, 2))
    for p in nb.prange(nc):
        U = np.empty((T, 3*H), F4); B = np.empty((9, T, H), F4)
        for m in range(p*M//nc, (p + 1)*M//nc): _seq(X[m], A, c, WT, b, d, S1[m], S2[m], U, *_9(B)); ac[p, 0] += (B[0] >= 0).mean(); ac[p, 1] += (B[2] >= 1).mean()
    return ac.sum(0)/M


@nb.njit(cache=True)
def _9(B): return B[0], B[1], B[2], B[3], B[4], B[5], B[6], B[7], B[8]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _vuelta(X, A, c, WT, b, d, G1, G2, nc, gA, gc, gW, gb, gd):
    M, T = X.shape; H = len(c); u = F4(1); d0, d1, d2, d3, kk, yy, gam = d; W = np.ascontiguousarray(WT.T)
    for p in nb.prange(nc):
        U = np.empty((T, 3*H), F4); B = np.empty((9, T, H), F4); GY = np.empty((T, 3*H), F4); s1 = np.empty(H, F4); s2 = np.empty(H, F4); EB = np.empty((T, H), F4); lW = np.zeros((H, 3*H), F4); GE = np.empty((T, H), F4)
        for m in range(p*M//nc, (p + 1)*M//nc):
            E, P1, P2, Q1, Q2, R, Z, N, HH = _9(B); _seq(X[m], A, c, WT, b, d, s1, s2, U, E, P1, P2, Q1, Q2, R, Z, N, HH); x = X[m]; a1 = np.zeros(H, F4); a2 = np.zeros(H, F4); a = np.zeros(6, F4)
            for t in range(T - 1, -1, -1):
                for h in range(H):
                    e1 = -gam*a1[h]; e2 = -a2[h]
                    if t == T - 1: e1 += G1[m, h]; e2 += G2[m, h]
                    q2 = P2[t, h] - u; q1 = P1[t, h] - u; g2 = a2[h] + e2/(u + PI2*q2*q2); g1 = a1[h] + e1/(u + PI2*q1*q1) - kk*g2; i = HH[t, h]; v1 = Q1[t, h]; v2 = Q2[t, h]
                    a[0] += g1*v1; a[1] += g1*i; a[2] += g2*v2; a[3] += g2*i; a[4] -= g2*P1[t, h]; a[5] -= g1*v2; gh = d1*g1 + d3*g2; a1[h] = d0*g1; a2[h] = d2*g2 - yy*g1
                    un = U[t, 2*H+h]; uz = U[t, H+h]; ur = U[t, h]; gn = (u - Z[t, h])*gh/(u + PI2*un*un); GY[t, 2*H+h] = gn; GY[t, H+h] = -N[t, h]*gh/(u + PI2*uz*uz); GY[t, h] = gn*b[3*H+h]/(u + PI2*ur*ur); gb[p, 3*H+h] += gn*R[t, h]
            np.dot(GY, W, GE)
            for t in range(T):
                xa = x[t-1] if t > 0 else F4(0); xb = x[t]; xc = x[t+1] if t < T - 1 else F4(0)
                for h in range(3*H): gb[p, h] += GY[t, h]
                for h in range(H):
                    g = GE[t, h]/(u + PI2*E[t, h]*E[t, h]); gA[p, h, 0] += g*xa; gA[p, h, 1] += g*xb; gA[p, h, 2] += g*xc; gc[p, h] += g
                for k in range(H):
                    if E[t, k] >= 0:
                        w = lW[k]
                        for h in range(3*H): w[h] += GY[t, h]
            for k in range(6): gd[p, k] += a[k]
        gW[p] = lW


class _G(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, A, c, WT, b, d):
        e = [np.ascontiguousarray(v.detach().numpy()).copy() if v is not X else np.ascontiguousarray(v.numpy()) for v in (X, A, c, WT, b, d)]; e[5] = np.append(e[5], F4(.5)).astype(F4); S1, S2 = (np.empty((len(e[0]), len(e[2])), F4) for _ in range(2)); _G.act = _ida(*e, S1, S2); ctx.e = e; return torch.from_numpy(S1), torch.from_numpy(S2)
    @staticmethod
    def backward(ctx, G1, G2):
        e = ctx.e; nc = nb.get_num_threads(); g = [np.zeros((nc, *v), F4) for v in (e[1].shape, e[2].shape, e[3].shape, e[4].shape, (6,))]; _vuelta(*e, np.ascontiguousarray(G1.numpy()), np.ascontiguousarray(G2.numpy()), nc, *g); return None, *[torch.from_numpy(v.sum(0)) for v in g]


class TSGRU(nn.Module):
    """Una TS-GRU oficial sobre X [B, T, C]: espigas mezcladas del ultimo paso, [B, C*H]."""
    def __init__(self, H=128):
        super().__init__(); self.conv, self.ih = nn.Conv2d(1, H, (1, 3)), nn.Linear(H, 3*H); self.hh_bias = nn.Parameter(nn.Linear(H, 3*H).bias.detach().clone()); self.g, self.be = nn.Parameter(torch.ones(H)), nn.Parameter(torch.zeros(H))      # inicios por defecto de PyTorch, como el codigo oficial
        self.dec, self.al_s, self.al_l = nn.Parameter(torch.tensor([.8, .2, .3, .7, .8, .1])), nn.Parameter(torch.randn(H)), nn.Parameter(torch.randn(H)); self.register_buffer('m', torch.zeros(3)); self.register_buffer('S', torch.eye(3)); self.H = H
    @torch.no_grad()
    def calibrar(self, X):
        v = nn.functional.pad(X.transpose(1, 2), (1, 1)).unfold(-1, 3, 1).reshape(-1, 3).double(); self.m.copy_(v.mean(0)); q = v - v.mean(0); self.S.copy_(q.T @ q/len(q))
    def coef(self):
        K = self.conv.weight.view(self.H, 3); s = torch.sqrt(torch.einsum('hi,ij,hj->h', K, self.S, K) + 1e-5); A = K*(self.g/s)[:, None]; c = self.be - A @ self.m; b = torch.cat([self.ih.bias[:2*self.H] + self.hh_bias[:2*self.H], self.ih.bias[2*self.H:], self.hh_bias[2*self.H:]]); return A, c, b
    def forward(self, X):
        B, T, C = X.shape; A, c, b = self.coef(); sl, ss = _G.apply(X.transpose(1, 2).reshape(B*C, T), A, c, self.ih.weight.t(), b, self.dec); return (self.al_s*ss + self.al_l*sl).view(B, C*self.H)


class TSGRU2(nn.Module):
    ne1 = 21
    def __init__(self, q9=None, H=128): super().__init__(); self.r1, self.r2, self.s = TSGRU(H), TSGRU(H), nn.Linear(35*H, 1)
    def calibrar2(self, X, Xf): self.r1.calibrar(X); self.r2.calibrar(Xf)
    def forward(self, X, Xf, audit=False): z = self.s(torch.cat([self.r1(X), self.r2(Xf)], -1)).squeeze(-1); return {'z': z} if audit else z


import red_micro as RM
RM.CATALOGO |= {'TSGRU': lambda q: TSGRU2(q)}


if __name__ == '__main__':                                                                    # comprobacion contra una version literal con autograd
    import time; torch.manual_seed(1); H = 128; r = TSGRU(H); X = torch.randn(6, 32, 5); r.calibrar(torch.randn(50, 32, 5))
    class At(torch.autograd.Function):
        @staticmethod
        def forward(c, x): c.save_for_backward(x); return (x >= 0).to(x)
        @staticmethod
        def backward(c, g): x, = c.saved_tensors; return g/(1 + (math.pi*x)**2)
    f = At.apply
    def literal(r, X):
        B, T, C = X.shape; x = X.permute(0, 2, 1).unsqueeze(1); h = nn.functional.conv2d(nn.functional.pad(x, (1, 1)), r.conv.weight, r.conv.bias); K = r.conv.weight.view(H, 3); mu = K @ r.m + r.conv.bias; va = torch.einsum('hi,ij,hj->h', K, r.S, K); h = (h - mu[None, :, None, None])/torch.sqrt(va + 1e-5)[None, :, None, None]*r.g[None, :, None, None] + r.be[None, :, None, None]
        e = f(h - 1.).permute(0, 2, 3, 1).reshape(B*C, T, H); v1 = v2 = torch.zeros(B*C, H); d = r.dec
        for t in range(T):
            y = r.ih(e[:, t]).split(H, 1); q = r.hh_bias.split(H); R_ = f(y[0] + q[0]); Z = f(y[1] + q[1]); N = f(y[2] + R_*q[2]); i = (1 - Z)*N; v1 = d[0]*v1 + d[1]*i - d[5]*v2; v2 = d[2]*v2 + d[3]*i - d[4]*v1; ss, sl = f(v2 - 1.), f(v1 - 1.); o = r.al_s*ss + r.al_l*sl; v1 = v1 - .5*sl; v2 = v2 - ss
        return o.reshape(B, C*H)
    for esc in (1., 3.):
        with torch.no_grad(): r.ih.weight.mul_(esc); r.g.mul_(esc)
        w = torch.randn(6, 5*H); a, b = r(X), literal(r, X); P = [(k, p) for k, p in r.named_parameters() if k != 'conv.bias']; ga, gb_ = (torch.autograd.grad((o*w).sum(), [p for _, p in P]) for o in (a, b)); print('salida', float((a - b).abs().max()), 'no nulas', int((b != 0).sum()), 'gradientes', {k: f'{float((u - v).abs().max()/v.abs().max().clamp_min(1e-9)):.1e}' for (k, _), u, v in zip(P, ga, gb_)})
    torch.set_num_threads(4); R = TSGRU2(); print('parametros activos', sum(p.numel() for k, p in R.named_parameters())); x, xf = torch.randn(512, 32, 21), torch.randn(512, 32, 14); R.calibrar2(x, xf)
    for k in range(4):
        t = time.time(); z = R(x, xf); t1 = time.time(); z.square().sum().backward(); print('ida', round(t1 - t, 2), 's vuelta', round(time.time() - t1, 2), 's', 'activas codificador y soma', _G.act.round(3))
