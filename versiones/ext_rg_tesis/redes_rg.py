"""Base, control y promedio de RG, con los MISMOS datos. No modifica ext_micro."""
import sys; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import red_micro as RM, torch, torch.nn as nn, torch.nn.functional as F


class Memoria(RM.CapaRG):
    """La misma memoria TS-LIF recurrente, sin atencion. modo: 'nada' (solo ultimo estado) o 'uniforme' (promedio de los 32 pasos)."""
    def __init__(self, *a, lectura='nada', **k):
        super().__init__(*a, **k); self.lectura = lectura
        for n in ('wq', 'wk', 'rpb') + (('wv',) if lectura == 'nada' else ()): delattr(self, n)
    def forward(self, x, q):
        import recurrente as RE
        f = lambda r: .02 + .48*torch.sigmoid(r); D, V, sd, ss, a = RE.rtslif(self.wi(x), self.wg(x), self.U, self.Ug, self.l0, f(self.rho_d), f(self.rho_s)); self.tasa = ss.mean((0, 1)); return (self.wv(torch.cat([D, V], -1)).mean(1) if self.lectura == 'uniforme' else None), None, torch.cat([D[:, -1], V[:, -1]], -1)


class RGb(RM.RG):
    """RG-B: promedia el pasado."""
    lectura = 'uniforme'
    def __init__(self, q9, qf):
        super().__init__(q9, qf); K = dict(dq=self.ne1 + 14, lectura=self.lectura); n = self.ls.n; self.ls, self.lr = Memoria(self.ne1, n, (1., 2., 4., 8.), 1., **K), Memoria(14, self.lr.n, (.1, .3, .8, 2.), .1, **K)


class RGs(RGb):
    """RG-S: base sin atencion ni perillas."""
    lectura = 'nada'
    def __init__(self, q9, qf):
        super().__init__(q9, qf); nc0, nc = self.wc.in_features, 2*(self.ls.n + self.lr.n); n1 = self.wc.out_features; self.wc = nn.Linear(nc, n1, bias=False); nn.init.xavier_uniform_(self.wc.weight, gain=.5); self.lec = nn.Linear(self.lec.in_features - nc0 + nc, 1); nn.init.xavier_uniform_(self.lec.weight); nn.init.zeros_(self.lec.bias)
        for k in ('us', 'ur', 'cs', 'cr'): delattr(self, k)
        with torch.no_grad(): self.lec.weight[:, -nc:] = 0
    def forward(self, X, xf, audit=False):
        x = X[:, -1]; es, er = self.ls(X, None)[2], self.lr(xf, None)[2]; c = torch.cat([es, er], -1); E = self.codificar_2(x[:, :10], xf); v1, P1 = self.capa_v(self.w1(E) + self.wc(c)[:, None]); v2, P2 = self.capa_v(self.w2(P1)); z = self.lec(torch.cat([E.mean(1), P1.mean(1), P2.mean(1), v1, v2, c], -1)).squeeze(-1)
        return {'z': z, 'tasas': torch.cat([P1.mean((0, 1)), P2.mean((0, 1)), self.ls.tasa, self.lr.tasa])} if audit else z


class RGsp(RGb):
    """RG-Sp: un bloque denso TS-LIF por memoria sustituye a la atencion. Ve el ultimo estado y el contexto; no mira pasos anteriores."""
    lectura = 'nada'
    def __init__(self, q9, qf, m=31):
        super().__init__(q9, qf); d = self.ne1 + 14; self.b1s, self.b1r = nn.Linear(2*self.ls.n + d, m), nn.Linear(2*self.lr.n + d, m); self.b2s, self.b2r = nn.Linear(2*m, self.ls.n, bias=False), nn.Linear(2*m, self.lr.n, bias=False)
        for w in (self.b1s, self.b1r): nn.init.xavier_uniform_(w.weight); nn.init.constant_(w.bias, .25*.9/.7)
        for w in (self.b2s, self.b2r): nn.init.xavier_uniform_(w.weight, gain=.5)
    def bloque(self, e, q, w1, w2, K): v, s = self.capa_v(w1(torch.cat([e, q], -1))[:, None].expand(-1, K, -1).contiguous()); return w2(torch.cat([v, s.mean(1)], -1)), s.mean((0, 1))
    def forward(self, X, xf, audit=False):
        x = X[:, -1]; q = torch.cat([x, xf[:, -1]], -1); es, er = self.ls(X, q)[2], self.lr(xf, q)[2]; E = self.codificar_2(x[:, :10], xf); K = E.shape[1]; (rs, t1), (rr, t2) = self.bloque(es, q, self.b1s, self.b2s, K), self.bloque(er, q, self.b1r, self.b2r, K); c = torch.cat([es, rs, er, rr], -1)
        v1, P1 = self.capa_v(self.w1(E) + self.wc(c)[:, None]); v2, P2 = self.capa_v(self.w2(P1)); p = P2.mean(1); z0 = self.lec(torch.cat([E.mean(1), P1.mean(1), p, v1, v2, c], -1)).squeeze(-1)
        t = lambda r, u, k: (torch.sigmoid(k(torch.cat([p, r], -1)).squeeze(-1)), (F.normalize(u(p), dim=-1, eps=1e-6)*r).sum(-1)); (l1, h1), (l2, h2) = t(rs, self.us, self.cs), t(rr, self.ur, self.cr); z = z0 + l1*h1 + l2*h2
        return {'z': z, 'z0': z0, 'delta': l1*h1, 'delta_f': l2*h2, 'lambda_f': l2, 'tasas': torch.cat([P1.mean((0, 1)), P2.mean((0, 1)), self.ls.tasa, self.lr.tasa, t1, t2])} if audit else z


RM.CATALOGO |= {'RG-S': lambda q: RGs(q, RM._qf()), 'RG-Sp': lambda q: RGsp(q, RM._qf()), 'RG-B': lambda q: RGb(q, RM._qf())}
