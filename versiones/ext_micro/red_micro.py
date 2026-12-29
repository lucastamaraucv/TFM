"""Redes de la campana micro. CSr = TS-LIF-CTX-S con el bucle rapido (mismas ecuaciones y mismos pesos iniciales). MR y siguientes: rama rapida de 100 ms."""
import sys, math; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import torch, torch.nn as nn, torch.nn.functional as F
import red_cs as RC, red_n1 as N, rapido as Q


class CSr(RC.RedCS):
    def capa_r(self, w, s):
        """s [B, 6, n] espigas por micropaso -> espigas del soma [B, 6, m]."""
        I = w(s); m = I.shape[-1]; o = N.OCU; c = lambda v: I.new_full((m,), v); return Q.tslif(I, c(o['td']), c(o['ts']), c(o['a']), c(o['gd']), 1, o['b'], o['c'], 1 - o['b'], o['gs'], True)[3]

    def codificar_r(self, x):
        with torch.no_grad():
            I = (.48 + 2.08*(x[..., None] - self.lo)/self.an).clamp(-10, 10).flatten(-2)[:, None].expand(-1, 6, -1); o = N.ENC; c = lambda v: I.new_full((80,), v)
            _, _, d, s = Q.tslif(I.contiguous(), c(o['td']), c(o['ts']), c(o['a']), c(o['gd']), 1, o['b'], o['c'], 1 - o['b'], o['gs'], True); return torch.cat([d, s], -1)

    def presente(self, x):
        E = self.codificar_r(x); P1 = self.capa_r(self.w1, E); P2 = self.capa_r(self.w2, P1); self._esp = tuple(e.transpose(1, 2) for e in (E, P1, P2)); p = P2.mean(1); return p, self.lec(torch.cat([E.mean(1), P1.mean(1), p], -1)).squeeze(-1)

    def memoria(self, x):
        td, ts = .02 + .48*torch.sigmoid(self.rho_d), .02 + .48*torch.sigmoid(self.rho_s); D, V, sd, ss = Q.tslif(self.in_proj(x), td, ts, self.ad, self.gd, 6); return D, V, .25*sd + .75*ss


class MR(CSr):
    """TS-LIF-MR: CS + rama rapida de 32 tramos REALES de 100 ms (un paso de neurona por tramo, sin micropasos repetidos). Todas las neuronas ocultas TS-LIF.
    modo_f: 'dinamico' (espigas = claves) | 'retardo' (gemela: perfiles temporales fijos aprendidos). entrada_p: los potenciales finales y el contexto rapido entran tambien como corriente en la capa P1 del presente."""
    def __init__(self, q9, nf=24, cf=14, tf=32, cab=4, dk=4, modo_f='dinamico', entrada_p=False, semividas=(.1, .3, .8, 2.), **k):
        super().__init__(q9, **k); self.nf, self.tf, self.cab, self.dk, self.modo_f, self.entrada_p = nf, tf, cab, dk, modo_f, entrada_p; li = nn.Linear
        a = 2.**(-.1/torch.tensor(semividas).repeat_interleave(nf//len(semividas))); self.register_buffer('adf', a); self.register_buffer('gdf', .5*(1 - a)); self.wf = li(cf, nf, bias=False); self.rho_df, self.rho_sf = nn.Parameter(torch.full((nf,), math.log(1/3))), nn.Parameter(torch.zeros(nf))
        self.wvf, self.wuf, self.compf = li(2*nf, nf, bias=False), li(32, nf), li(32 + nf, 1)
        for m, g in ((self.wf, 1.), (self.wvf, .5), (self.wuf, 1.), (self.compf, .05)): nn.init.xavier_uniform_(m.weight, gain=g)
        nn.init.constant_(self.wuf.bias, 1/math.sqrt(nf)); nn.init.constant_(self.compf.bias, -1.)
        if entrada_p: self.w1f = li(3*nf, 32, bias=False); nn.init.xavier_uniform_(self.w1f.weight, gain=.5)
        b = -torch.tensor([math.log(2), math.log(2)/3, math.log(2)/10, 0.]).repeat_interleave(cab//4)[:, None]*torch.arange(1, tf, dtype=torch.float32)[None]
        if modo_f == 'dinamico': self.wqf, self.wkf = li(10 + cf, cab*dk, bias=False), li(nf, cab*dk, bias=False); nn.init.xavier_uniform_(self.wqf.weight); nn.init.xavier_uniform_(self.wkf.weight); self.rpbf = nn.Parameter(b)
        else: self.rpbf = nn.Parameter(b.repeat_interleave(nf//cab, 0))

    def rapida(self, x, xf):
        B, T, _ = xf.shape; td, ts = .02 + .48*torch.sigmoid(self.rho_df), .02 + .48*torch.sigmoid(self.rho_sf); D, V, sd, ss = Q.tslif(self.wf(xf), td, ts, self.adf, self.gdf, 1); self._ff = ss.mean((0, 1)); val = self.wvf(torch.cat([D, V], -1)); b = F.pad(self.rpbf, (1, 0)).flip(-1)
        if self.modo_f == 'dinamico':
            q = self.wqf(torch.cat([x, xf[:, -1]], -1)).view(B, self.cab, self.dk); k = self.wkf(.25*sd + .75*ss).view(B, T, self.cab, self.dk); a = torch.softmax(torch.einsum('bhd,bthd->bht', q, k)/math.sqrt(self.dk) + b[None], -1); r = torch.einsum('bht,bthc->bhc', a, val.view(B, T, self.cab, -1)).flatten(1)
        else: a = torch.softmax(b, -1); r = (a.t()[None]*val).sum(1)
        return r, a, D[:, -1], V[:, -1]

    def presente_f(self, x, extra):
        E = self.codificar_r(x); w = (lambda s: self.w1(s) + extra[:, None]) if extra is not None else self.w1; P1 = self.capa_r(w, E); P2 = self.capa_r(self.w2, P1); p = P2.mean(1); self._t = torch.cat([P1.mean((0, 1)), P2.mean((0, 1)), self._ff]); return p, self.lec(torch.cat([E.mean(1), P1.mean(1), p], -1)).squeeze(-1)

    def forward(self, X, Xf, audit=False):
        x = X[:, -1]; rf, af, Dt, Vt = self.rapida(x, Xf); p, z0 = self.presente_f(x, self.w1f(torch.cat([Dt, Vt, rf], -1)) if self.entrada_p else None); D, V, E = self.memoria(X[:, :-1]); r, a, _ = self.atencion(x, D, V, E)
        u = F.normalize(self.direction(p), dim=-1, eps=1e-6); la = torch.sigmoid(self.comp(torch.cat([p, r], -1)).squeeze(-1)); uf = F.normalize(self.wuf(p), dim=-1, eps=1e-6); lf = torch.sigmoid(self.compf(torch.cat([p, rf], -1)).squeeze(-1))
        dl, df = la*(u*r).sum(-1), lf*(uf*rf).sum(-1); z = z0 + dl + df; return {'z': z, 'z0': z0, 'delta': dl, 'delta_f': df, 'lambda': la, 'lambda_f': lf, 'a_f': af, 'tasas': self._t} if audit else z


class CS10(CSr):
    def forward(self, X, Xf=None, audit=False):
        o = super().forward(X, audit=audit)
        if audit: o['tasas'] = torch.cat([o['tasas']['P1'], o['tasas']['P2']])
        return o


class GRU2(nn.Module):
    """Rival con la MISMA entrada: una GRU por rama (1 s y 100 ms), concatenadas y lectura lineal. h=(42, 42) -> 13,9 k con 14 canales."""
    def __init__(self, q9, h=(42, 42), cf=14, tipo='GRU'): super().__init__(); import gru_rapida; R = gru_rapida.GRUr if tipo == 'GRU' else getattr(nn, tipo); self.rap = tipo == 'GRU'; self.g1 = R(10, h[0], batch_first=True) if h[0] else None; self.g2 = R(cf, h[1], batch_first=True) if h[1] else None; self.s = nn.Linear(sum(h), 1)
    def forward(self, X, Xf, audit=False):
        h = torch.cat([g(v) if self.rap else g(v)[0][:, -1] for g, v in ((self.g1, X), (self.g2, Xf)) if g is not None], -1); z = self.s(h).squeeze(-1); return ({'z': z} | ({'aux': self.haux(h)} if hasattr(self, 'haux') else {})) if audit else z


def perdida(o, y, wn, wp, c0=.3):
    ce = lambda z: (-wp*y*F.logsigmoid(z) - wn*(1 - y)*F.logsigmoid(-z)).mean(); l = ce(o['z'])
    if 'z0' in o: l = l + c0*ce(o['z0'])
    if 'tasas' in o: t = o['tasas']; l = l + .01*(F.relu(.05 - t).pow(2) + F.relu(t - .75).pow(2)).mean()
    return l


CATALOGO = {'CS10': lambda q: CS10(q), 'GRU10': lambda q: GRU2(q, (58, 0)), 'GRU2': lambda q: GRU2(q), 'MR': lambda q: MR(q), 'MR-R': lambda q: MR(q, modo_f='retardo'), 'MRp': lambda q: MR(q, entrada_p=True), 'MRp-R': lambda q: MR(q, entrada_p=True, modo_f='retardo')}


class MR2(MR):
    """MR + codificacion en poblacion (TS-LIF fijas) de las senales rapidas: ultimo tramo de 100 ms y tres trazas dendriticas pasivas (semividas 0,3, 1 y 3 s) de los 14 canales. qf [56, 5]: cuantiles 0,01-0,25-0,5-0,75-0,99 de entrenamiento."""
    TRAZAS = (.3, 1., 3.)
    def __init__(self, q9, qf, n1=32, trazas=True, **k):
        super().__init__(q9, **k); j = torch.arange(self.tf - 1, -1, -1, dtype=torch.float32)*.1; w = torch.stack([2.**(-j/t) for t in self.TRAZAS], 1); self.register_buffer('wt', w/w.sum(0)); self.trazas = trazas; qf = torch.as_tensor(qf, dtype=torch.float32); qf = qf if trazas else qf[:14]
        self.register_buffer('lof', qf[:, :-1].clone()); self.register_buffer('anf', (qf[:, 1:] - qf[:, :-1]).clamp_min(1e-2)); ne = 160 + 2*4*len(qf); self.w1, self.w2, self.lec = nn.Linear(ne, n1), nn.Linear(n1, 32), nn.Linear(ne + n1 + 32, 1)
        for m in (self.w1, self.w2, self.lec): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        if self.entrada_p: self.w1f = nn.Linear(3*self.nf, n1, bias=False); nn.init.xavier_uniform_(self.w1f.weight, gain=.5)

    def senales(self, xf):
        u = xf[:, -1]; return torch.cat([u, torch.einsum('btc,tk->bkc', xf, self.wt).flatten(1)], -1) if self.trazas else u

    def codificar_2(self, x, xf):
        with torch.no_grad():
            s = self.senales(xf); I = torch.cat([(.48 + 2.08*(x[..., None] - self.lo)/self.an).flatten(-2), (.48 + 2.08*(s[..., None] - self.lof)/self.anf).flatten(-2)], -1).clamp(-10, 10); n = I.shape[-1]; o = N.ENC; c = lambda v: I.new_full((n,), v)
            _, _, d, sm = Q.tslif(I[:, None].expand(-1, 6, -1).contiguous(), c(o['td']), c(o['ts']), c(o['a']), c(o['gd']), 1, o['b'], o['c'], 1 - o['b'], o['gs'], True); return torch.cat([d, sm], -1)

    @torch.no_grad()
    def calibrar2(self, x, xf):
        x = x[:, -1] if x.ndim == 3 else x; o = .25*.9/(.9 - .2); s = self.codificar_2(x, xf)
        for w in (self.w1, self.w2): w.bias += o - w(s).flatten(0, 1).mean(0); s = self.capa_r(w, s)

    def rapida(self, x, xf): self._xf = xf; return super().rapida(x, xf)

    def presente_f(self, x, extra):
        E = self.codificar_2(x, self._xf); w = (lambda s: self.w1(s) + extra[:, None]) if extra is not None else self.w1; P1 = self.capa_r(w, E); P2 = self.capa_r(self.w2, P1); p = P2.mean(1); self._t = torch.cat([P1.mean((0, 1)), P2.mean((0, 1)), self._ff]); return p, self.lec(torch.cat([E.mean(1), P1.mean(1), p], -1)).squeeze(-1)


import os
def _qf(): import numpy as np; return np.load('C:/datos_tslif/micro_prep/qf.npy')
CATALOGO |= {'MR2': lambda q: MR2(q, _qf()), 'MR2p': lambda q: MR2(q, _qf(), entrada_p=True), 'MR2-R': lambda q: MR2(q, _qf(), modo_f='retardo'), 'MR2p-R': lambda q: MR2(q, _qf(), entrada_p=True, modo_f='retardo'), 'MR2pg': lambda q: MR2(q, _qf(), entrada_p=True, nf=48, cab=4, dk=6, n1=64), 'GRU2g': lambda q: GRU2(q, (60, 80))}


class MR3(MR2):
    """MR2 con: (a) rama rapida de DOS capas TS-LIF (la primera forma detectores no lineales por tramo; la segunda es la memoria que mira la atencion); (b) las capas del presente y la salida usan las espigas de los dos compartimentos, dendrita y soma."""
    def __init__(self, q9, qf, m1=64, n1=48, nf=48, dk=6, **k):
        super().__init__(q9, qf, n1=n1, nf=nf, dk=dk, entrada_p=True, **k); self.m1 = m1; a = 2.**(-.1/torch.tensor([.05, .1, .2, .4]).repeat_interleave(m1//4)); self.register_buffer('ad1', a); self.register_buffer('gd1', .5*(1 - a)); ne = self.w1.in_features
        self.wa, self.wb = nn.Linear(14, m1), nn.Linear(2*m1, nf); self.w2, self.lec = nn.Linear(2*n1, 32), nn.Linear(ne + 2*n1 + 64, 1); self.rho_d1, self.rho_s1 = nn.Parameter(torch.full((m1,), math.log(1/3))), nn.Parameter(torch.zeros(m1))
        for m, g in ((self.wa, 1.), (self.wb, 1.), (self.w2, 1.), (self.lec, 1.)): nn.init.xavier_uniform_(m.weight, gain=g); nn.init.zeros_(m.bias)
        with torch.no_grad(): self.wa.bias.uniform_(-.5, .5)

    def rapida(self, x, xf):
        self._xf = xf; B, T, _ = xf.shape; f = lambda r: .02 + .48*torch.sigmoid(r); _, _, d1, s1 = Q.tslif(self.wa(xf), f(self.rho_d1), f(self.rho_s1), self.ad1, self.gd1, 1); self._f1 = s1.mean((0, 1))
        D, V, sd, ss = Q.tslif(self.wf(xf) + self.wb(torch.cat([d1, s1], -1)), f(self.rho_df), f(self.rho_sf), self.adf, self.gdf, 1); self._ff = torch.cat([ss.mean((0, 1)), self._f1]); val = self.wvf(torch.cat([D, V], -1)); b = F.pad(self.rpbf, (1, 0)).flip(-1)
        if self.modo_f == 'dinamico':
            q = self.wqf(torch.cat([x, xf[:, -1]], -1)).view(B, self.cab, self.dk); k = self.wkf(.25*sd + .75*ss).view(B, T, self.cab, self.dk); a = torch.softmax(torch.einsum('bhd,bthd->bht', q, k)/math.sqrt(self.dk) + b[None], -1); r = torch.einsum('bht,bthc->bhc', a, val.view(B, T, self.cab, -1)).flatten(1)
        else: a = torch.softmax(b, -1); r = (a.t()[None]*val).sum(1)
        return r, a, D[:, -1], V[:, -1]

    def capa_2(self, I):
        m = I.shape[-1]; o = N.OCU; c = lambda v: I.new_full((m,), v); return Q.tslif(I, c(o['td']), c(o['ts']), c(o['a']), c(o['gd']), 1, o['b'], o['c'], 1 - o['b'], o['gs'], True)[2:]

    @torch.no_grad()
    def calibrar2(self, x, xf):
        x = x[:, -1]; o = .25*.9/(.9 - .2); s = self.codificar_2(x, xf)
        for w in (self.w1, self.w2): w.bias += o - w(s).flatten(0, 1).mean(0); s = torch.cat(self.capa_2(w(s)), -1)

    def presente_f(self, x, extra):
        E = self.codificar_2(x, self._xf); d1, s1 = self.capa_2(self.w1(E) + extra[:, None]); P1 = torch.cat([d1, s1], -1); d2, s2 = self.capa_2(self.w2(P1)); p = s2.mean(1); self._t = torch.cat([s1.mean((0, 1)), s2.mean((0, 1)), self._ff]); return p, self.lec(torch.cat([E.mean(1), P1.mean(1), d2.mean(1), p], -1)).squeeze(-1)


CATALOGO |= {'MR3': lambda q: MR3(q, _qf()), 'MR3-R': lambda q: MR3(q, _qf(), modo_f='retardo'), 'GRU2x': lambda q: GRU2(q, (90, 120)), 'LSTM2g': lambda q: GRU2(q, (52, 70), tipo='LSTM')}


class MR4(MR2):
    """MR2 con lectura tambien del potencial de membrana de las dos capas TS-LIF del presente (pot) y, si ne1 = 21, la rama de 1 s ampliada con 11 canales de libro y operaciones."""
    def __init__(self, q9, qf, n1=64, nf=48, dk=6, ne1=10, pot=True, **k):
        super().__init__(q9, qf, n1=n1, nf=nf, dk=dk, entrada_p=True, **k); self.ne1, self.pot = ne1, pot; ne = self.w1.in_features
        if ne1 != 10:
            self.in_proj = nn.Linear(ne1, 32, bias=False); nn.init.xavier_uniform_(self.in_proj.weight)
            if self.modo == 'dinamico': self.wq = nn.Linear(ne1, 20, bias=False); nn.init.xavier_uniform_(self.wq.weight)
        if pot: self.lec = nn.Linear(ne + 2*n1 + 64, 1); nn.init.xavier_uniform_(self.lec.weight); nn.init.zeros_(self.lec.bias)

    def capa_v(self, I):
        m = I.shape[-1]; o = N.OCU; c = lambda v: I.new_full((m,), v); _, v, _, s = Q.tslif(I, c(o['td']), c(o['ts']), c(o['a']), c(o['gd']), 1, o['b'], o['c'], 1 - o['b'], o['gs'], True); return v.mean(1), s

    def presente_f(self, x, extra):
        E = self.codificar_2(x[:, :10], self._xf); v1, P1 = self.capa_v(self.w1(E) + extra[:, None]); v2, P2 = self.capa_v(self.w2(P1)); p = P2.mean(1); self._t = torch.cat([P1.mean((0, 1)), P2.mean((0, 1)), self._ff]); return p, self.lec(torch.cat([E.mean(1), P1.mean(1), p] + ([v1, v2] if self.pot else []), -1)).squeeze(-1)

    def rapida(self, x, xf): return super().rapida(x[:, :10], xf)

    def calibrar2(self, x, xf): return super().calibrar2(x[:, :, :10], xf)


class GRU2e(GRU2):
    ne1 = 21
    def __init__(self, q9, h=(42, 42)): super().__init__(q9, h); import gru_rapida; self.g1 = gru_rapida.GRUr(21, h[0], batch_first=True)


CATALOGO |= {'MR4': lambda q: MR4(q, _qf()), 'MR4e': lambda q: MR4(q, _qf(), ne1=21), 'MR4e-R': lambda q: MR4(q, _qf(), ne1=21, modo_f='retardo'), 'GRU2e': lambda q: GRU2e(q), 'GRU2eg': lambda q: GRU2e(q, (60, 80))}


class CapaRG(nn.Module):
    """Capa TS-LIF recurrente con fuga modulada (recurrente.py) + atencion temporal sobre sus pasos: espigas = claves, potenciales = valores."""
    def __init__(self, c, n, semividas, dt, cab=4, dk=6, dq=24, T=32, modo='dinamico', rec=True, mod=True):
        super().__init__(); self.n, self.cab, self.dk, self.modo, self.rec, self.mod = n, cab, dk, modo, rec, mod; a = 2.**(-dt/torch.tensor(semividas).repeat_interleave(n//len(semividas))); self.l0 = nn.Parameter(torch.log(a/(1 - a))); self.wi, self.wg, self.wv = nn.Linear(c, n), nn.Linear(c, n), nn.Linear(2*n, n, bias=False)
        self.U, self.Ug = nn.Parameter(torch.randn(n, 2*n)*.1/math.sqrt(n)), nn.Parameter(torch.zeros(n, 2*n)); self.rho_d, self.rho_s = nn.Parameter(torch.full((n,), math.log(1/3))), nn.Parameter(torch.zeros(n))
        for m, g in ((self.wi, 1.), (self.wg, .1), (self.wv, .5)): nn.init.xavier_uniform_(m.weight, gain=g)
        nn.init.uniform_(self.wi.bias, -.5, .5); nn.init.zeros_(self.wg.bias); b = -torch.tensor([math.log(2), math.log(2)/3, math.log(2)/10, 0.]).repeat_interleave(cab//4)[:, None]*torch.arange(1, T, dtype=torch.float32)[None]
        if modo == 'dinamico': self.wq, self.wk = nn.Linear(dq, cab*dk, bias=False), nn.Linear(2*n, cab*dk, bias=False); nn.init.xavier_uniform_(self.wq.weight); nn.init.xavier_uniform_(self.wk.weight); self.rpb = nn.Parameter(b)
        else: self.rpb = nn.Parameter(b.repeat_interleave(n//cab, 0))

    def forward(self, x, q):
        import recurrente as RE
        B, T, _ = x.shape; f = lambda r: .02 + .48*torch.sigmoid(r); g = self.wg(x) if self.mod else x.new_zeros(B, T, self.n); U, Ug = (self.U, self.Ug) if self.rec else (self.U*0, self.Ug*0); D, V, sd, ss, a = RE.rtslif(self.wi(x), g, U, Ug if self.mod else self.Ug*0, self.l0, f(self.rho_d), f(self.rho_s)); val = self.wv(torch.cat([D, V], -1)); b = F.pad(self.rpb, (1, 0)).flip(-1); self.tasa = ss.mean((0, 1)); self.fuga = a
        if self.modo == 'dinamico': k = self.wk(torch.cat([sd, ss], -1)).view(B, T, self.cab, self.dk); A = torch.softmax(torch.einsum('bhd,bthd->bht', self.wq(q).view(B, self.cab, self.dk), k)/math.sqrt(self.dk) + b[None], -1); r = torch.einsum('bht,bthc->bhc', A, val.view(B, T, self.cab, -1)).flatten(1)
        else: A = torch.softmax(b, -1); r = (A.t()[None]*val).sum(1)
        return r, A, torch.cat([D[:, -1], V[:, -1]], -1)


class RG(MR2):
    """Dos memorias TS-LIF recurrentes con fuga modulada (1 s y 100 ms), cada una con su atencion y su perilla, y presente en poblacion TS-LIF. Todas las neuronas ocultas TS-LIF."""
    def __init__(self, q9, qf, ne1=21, ns=40, nr=40, n1=48, trazas=False, modo='dinamico', rec=True, mod=True, lenta=True, drop=0., solo_at=False, dk=6, cab=4):
        MR2.__init__(self, q9, qf, n1=n1, nf=24, entrada_p=False, trazas=trazas); self.drop, self.solo_at = drop, solo_at
        for k in ('in_proj', 'wv', 'direction', 'comp', 'wq', 'wk', 'wf', 'wvf', 'wuf', 'compf', 'wqf', 'wkf'): delattr(self, k)
        for k in ('rho_d', 'rho_s', 'rpb', 'rho_df', 'rho_sf', 'rpbf'): delattr(self, k)
        self.ne1 = ne1; dq = ne1 + 14; K = dict(modo=modo, rec=rec, mod=mod, dq=dq, dk=dk, cab=cab); self.ls, self.lr = CapaRG(ne1, ns, (1., 2., 4., 8.), 1., **K), CapaRG(14, nr, (.1, .3, .8, 2.), .1, **K); nc = (1 if solo_at else 3)*(ns + nr); self.wc = nn.Linear(nc, n1, bias=False); nn.init.xavier_uniform_(self.wc.weight, gain=.5)
        self.us, self.ur, self.cs, self.cr = nn.Linear(32, ns), nn.Linear(32, nr), nn.Linear(32 + ns, 1), nn.Linear(32 + nr, 1); self.lec = nn.Linear(self.w1.in_features + 2*n1 + 64 + nc, 1)
        for m, g in ((self.us, 1.), (self.ur, 1.), (self.cs, .05), (self.cr, .05), (self.lec, 1.)): nn.init.xavier_uniform_(m.weight, gain=g); nn.init.zeros_(m.bias)
        nn.init.constant_(self.us.bias, 1/math.sqrt(ns)); nn.init.constant_(self.ur.bias, 1/math.sqrt(nr)); nn.init.zeros_(self.lec.weight[:, -nc:].data)
        with torch.no_grad(): self.lec.weight[:, -nc:] = 0

    capa_v = MR4.capa_v

    @torch.no_grad()
    def calibrar2(self, X, xf):
        o = .25*.9/(.9 - .2); s = self.codificar_2(X[:, -1, :10], xf)
        for w in (self.w1, self.w2): w.bias += o - w(s).flatten(0, 1).mean(0); s = self.capa_v(w(s))[1]

    def forward(self, X, xf, audit=False):
        x = X[:, -1]; q = torch.cat([x, xf[:, -1]], -1); rs, As, es = self.ls(X, q); rr, Ar, er = self.lr(xf, q); c = torch.cat([rs, rr] if self.solo_at else [es, rs, er, rr], -1); E = self.codificar_2(x[:, :10], xf)
        if self.training and self.drop: E = E*(torch.rand(E.shape[0], 1, E.shape[2]) > self.drop)/(1 - self.drop); c = F.dropout(c, self.drop)
        v1, P1 = self.capa_v(self.w1(E) + self.wc(c)[:, None]); v2, P2 = self.capa_v(self.w2(P1)); p = P2.mean(1); h = torch.cat([E.mean(1), P1.mean(1), p, v1, v2, c], -1); z0 = self.lec(h).squeeze(-1); ax = self.haux(h) if hasattr(self, 'haux') and audit else None
        t = lambda r, u, k: (torch.sigmoid(k(torch.cat([p, r], -1)).squeeze(-1)), (F.normalize(u(p), dim=-1, eps=1e-6)*r).sum(-1)); (l1, h1), (l2, h2) = t(rs, self.us, self.cs), t(rr, self.ur, self.cr); z = z0 + l1*h1 + l2*h2
        return ({} if ax is None else {'aux': ax}) | {'z': z, 'z0': z0, 'delta': l1*h1, 'delta_f': l2*h2, 'lambda': l1, 'lambda_f': l2, 'a_s': As, 'a_f': Ar, 'tasas': torch.cat([P1.mean((0, 1)), P2.mean((0, 1)), self.ls.tasa, self.lr.tasa])} if audit else z


CATALOGO |= {'RG': lambda q: RG(q, _qf()), 'RG10': lambda q: RG(q, _qf(), ne1=10), 'RG-R': lambda q: RG(q, _qf(), modo='retardo'), 'RG-nomod': lambda q: RG(q, _qf(), mod=False), 'RG-norec': lambda q: RG(q, _qf(), rec=False), 'RGg': lambda q: RG(q, _qf(), ns=64, nr=64, n1=64)}
CATALOGO |= {'RGd': lambda q: RG(q, _qf(), drop=.1)}
# RGa: la atencion es el UNICO camino de las memorias hacia la decision (sin atajo desde el ultimo estado), como en TS-LIF-CTX
CATALOGO |= {'RGa': lambda q: RG(q, _qf(), solo_at=True), 'RGa-R': lambda q: RG(q, _qf(), solo_at=True, modo='retardo'), 'RGag': lambda q: RG(q, _qf(), solo_at=True, ns=64, nr=64, n1=64, dk=8), 'RGag-R': lambda q: RG(q, _qf(), solo_at=True, ns=64, nr=64, n1=64, modo='retardo')}


def con_aux(red):
    """Cabeza lineal extra (flujo y cambio del segundo siguiente), solo para la perdida de entrenamiento. No cambia la prediccion ni sus parametros."""
    red.haux = nn.Linear((red.lec if hasattr(red, 'lec') else red.s).in_features, 2); nn.init.zeros_(red.haux.weight); nn.init.zeros_(red.haux.bias); return red


CATALOGO |= {n + '+x': (lambda q, n=n: con_aux(CATALOGO[n](q))) for n in ('RG', 'RG-R', 'RGa', 'RGa-R', 'RGg', 'RGag', 'RGag-R', 'GRU2e', 'GRU2eg')}


class RG3(RG):
    """RG con una TERCERA memoria TS-LIF recurrente: 32 pasos de 5 s (160 s), con su atencion y su perilla. Tres escalas: 100 ms, 1 s y 5 s."""
    def __init__(self, q9, qf, nl=32, ns=40, nr=40, n1=48, modo='dinamico', solo_at=False, **k):
        super().__init__(q9, qf, ne1=35, ns=ns, nr=nr, n1=n1, modo=modo, solo_at=solo_at, **k); K = dict(modo=modo, dq=49, dk=k.get('dk', 6), cab=k.get('cab', 4)); nc0, nc = self.wc.in_features, (1 if solo_at else 3)*(ns + nr + nl); self.ls, self.ll = CapaRG(21, ns, (1., 2., 4., 8.), 1., **K), CapaRG(14, nl, (5., 15., 40., 100.), 5., **K)
        self.wc = nn.Linear(nc, n1, bias=False); nn.init.xavier_uniform_(self.wc.weight, gain=.5); self.lec = nn.Linear(self.lec.in_features - nc0 + nc, 1); nn.init.xavier_uniform_(self.lec.weight); nn.init.zeros_(self.lec.bias); self.ul, self.cl = nn.Linear(32, nl), nn.Linear(32 + nl, 1)
        for m, g in ((self.ul, 1.), (self.cl, .05)): nn.init.xavier_uniform_(m.weight, gain=g); nn.init.zeros_(m.bias)
        nn.init.constant_(self.ul.bias, 1/math.sqrt(nl))
        with torch.no_grad(): self.lec.weight[:, -nc:] = 0

    def forward(self, X, xf, audit=False):
        x = X[:, -1]; q = torch.cat([x, xf[:, -1]], -1); (rs, As, es), (rr, Ar, er), (rl, Al, el) = self.ls(X[..., :21], q), self.lr(xf, q), self.ll(X[..., 21:], q); c = torch.cat([rs, rr, rl] if self.solo_at else [es, rs, er, rr, el, rl], -1); E = self.codificar_2(x[:, :10], xf)
        v1, P1 = self.capa_v(self.w1(E) + self.wc(c)[:, None]); v2, P2 = self.capa_v(self.w2(P1)); p = P2.mean(1); h = torch.cat([E.mean(1), P1.mean(1), p, v1, v2, c], -1); z0 = self.lec(h).squeeze(-1)
        t = lambda r, u, k: (torch.sigmoid(k(torch.cat([p, r], -1)).squeeze(-1)), (F.normalize(u(p), dim=-1, eps=1e-6)*r).sum(-1)); (l1, h1), (l2, h2), (l3, h3) = t(rs, self.us, self.cs), t(rr, self.ur, self.cr), t(rl, self.ul, self.cl); z = z0 + l1*h1 + l2*h2 + l3*h3
        return ({'aux': self.haux(h)} if audit and hasattr(self, 'haux') else {}) | {'z': z, 'z0': z0, 'delta': l1*h1, 'delta_f': l2*h2, 'delta_l': l3*h3, 'lambda': l1, 'lambda_f': l2, 'a_s': As, 'a_f': Ar, 'a_l': Al, 'tasas': torch.cat([P1.mean((0, 1)), P2.mean((0, 1)), self.ls.tasa, self.lr.tasa, self.ll.tasa])} if audit else z


class GRU3(nn.Module):
    """Rival con la MISMA entrada de tres escalas: una GRU por escala."""
    ne1 = 35
    def __init__(self, h=(42, 42, 30)): super().__init__(); from gru_rapida import GRUr as R; self.g1, self.g2, self.g3 = R(21, h[0], batch_first=True), R(14, h[1], batch_first=True), R(14, h[2], batch_first=True); self.s = nn.Linear(sum(h), 1)
    def forward(self, X, Xf, audit=False): h = torch.cat([self.g1(X[..., :21].contiguous()), self.g2(Xf), self.g3(X[..., 21:].contiguous())], -1); z = self.s(h).squeeze(-1); return ({'z': z} | ({'aux': self.haux(h)} if hasattr(self, 'haux') else {})) if audit else z


CATALOGO |= {'RG3': lambda q: RG3(q, _qf()), 'RG3-R': lambda q: RG3(q, _qf(), modo='retardo'), 'RG3a': lambda q: RG3(q, _qf(), solo_at=True, ns=64, nr=64, nl=32, n1=64), 'RG3a-R': lambda q: RG3(q, _qf(), solo_at=True, ns=64, nr=64, nl=32, n1=64, modo='retardo'), 'GRU3': lambda q: GRU3(), 'GRU3g': lambda q: GRU3((60, 80, 48))}
CATALOGO |= {n + '+x': (lambda q, n=n: con_aux(CATALOGO[n](q))) for n in ('RG3', 'RG3-R', 'RG3a', 'RG3a-R', 'GRU3', 'GRU3g')}
