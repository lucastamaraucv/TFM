"""Pruebas sin etiquetas reales. Ninguna usa resultados."""
import sys, os; os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy'); sys.path[:0] = ['C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_ctx']
import numpy as np, torch; torch.set_num_threads(2)
import sin_memoria as SM, red_micro as RM, tialif_2h as T2, evaluar_tiempo as V, evaluar_memoria as E
D = V.datos('c3'); f = np.sort(np.random.default_rng(6).choice(D.ft, 512, replace=False)); x, xf, _ = D.lote(f); k = 0
def ok(c, t): global k; assert c, t; k += 1; print('OK', t)
def red(n, s=201): torch.manual_seed(s); r = RM.CATALOGO[n](D.q9); r.calibrar2(x, xf); return r.eval()
N = {n: red(n) for n in ('RG', 'RG-S', 'RG-SM', 'RG-S-SM')}; par = lambda r: sum(p.numel() for p in r.parameters())
ok(par(N['RG-SM']) == par(N['RG']) == 57819 and par(N['RG-S-SM']) == par(N['RG-S']) == 38945, 'mismos parámetros que las originales')
ok(all(torch.equal(p, q) for (a, p), (_, q) in zip(red('RG').named_parameters(), red('RG-SM').named_parameters()) if not a.endswith('l0') and not a.startswith(('w1', 'w2'))), 'mismos pesos iniciales con la misma semilla, salvo el olvido y la calibración')
x2, xf2 = x.clone(), xf.clone(); x2[:, :-1] = torch.randn_like(x2[:, :-1]); xf2[:, :-1] = torch.randn_like(xf2[:, :-1])
with torch.no_grad():
    s = {n: (r(x, xf), r(x2, xf2)) for n, r in N.items()}
    ok(torch.equal(*s['RG-S-SM']), 'sin memoria ni atención, cambiar el pasado no cambia nada'); ok(all(not torch.allclose(*s[n]) for n in ('RG', 'RG-S', 'RG-SM')), 'las otras tres sí ven el pasado')
    for nom, m, e in (('1 s', N['RG-SM'].ls, x), ('100 ms', N['RG-SM'].lr, xf)):
        h = lambda v: .02 + .48*torch.sigmoid(v); est = lambda u: SM.paso_suelto(m.wi(u), m.wg(u), m.U, m.Ug, m.l0, h(m.rho_d), h(m.rho_s)); e2 = e.clone(); e2[:, 7] += 1.; A, C = est(e), est(e2); otros = [t for t in range(32) if t != 7]
        ok(all(torch.equal(p[:, otros], q[:, otros]) for p, q in zip(A, C)) and not torch.equal(A[0][:, 7], C[0][:, 7]), f'memoria de {nom}: cambiar un paso solo cambia ese paso')
    ok(SM.RE.rtslif is SM._ORIG, 'la función original queda restaurada'); a1 = N['RG'](x, xf); N['RG-SM'](x, xf); ok(torch.equal(a1, N['RG'](x, xf)), 'RG original no se altera')
    o = N['RG-SM'](x, xf, audit=True); ok(all(torch.allclose(o[c].sum(-1), torch.ones(1), atol=1e-5) for c in ('a_s', 'a_f')), 'los pesos de atención suman uno')
H = T2.Escalon.apply; torch.manual_seed(1); B, T, n = 32, 32, 16; rq = lambda *s, e=1.: (torch.randn(*s)*e).requires_grad_(); e = [rq(B, T, n), rq(B, T, n, e=.5), rq(n, 2*n, e=.1), rq(n, 2*n, e=.05), rq(n), torch.full((n,), .14, requires_grad=True), torch.full((n,), .26, requires_grad=True)]; w = [torch.randn(B, T, n) for _ in range(4)]
o = SM.paso_suelto(*e); g1 = torch.autograd.grad(sum((u*v).sum() for u, v in zip(o, w)), e); a = torch.sigmoid(e[4] + e[1]); d = (1 - a)*e[0]; v = -.3*d + .9*e[0]; sd, ss = H(d - e[5]), H(v - e[6]); g2 = torch.autograd.grad(sum((u*q).sum() for u, q in zip((d, v, sd, ss), w)), e, allow_unused=True)
ok(all(float((p - q).abs().max()) < 1e-5 for p, q in zip(o, (d, v, sd, ss))), 'la salida coincide con la fórmula escrita aparte'); ok(all((q is None and float(p.abs().max()) == 0) or float((p - q).abs().max()/q.abs().max()) < 1e-4 for p, q in zip(g1, g2)), 'el gradiente coincide con el automático y las conexiones recurrentes reciben cero')
ve = E.veredicto; ok(ve(.004, [.003, .004, .005], [.003, .005], [.002, .004], .003, [.002, .004]) == 'A', 'veredicto A'); ok(ve(.0005, [.0004]*3, [.0003, .0008], [-.0004, .0001], .0006, [.0004, .0009]) == 'B', 'veredicto B'); ok(ve(.0005, [.0004]*3, [.0003, .0008], [-.0004, .0001], .003, [.002, .004]) == 'C', 'veredicto C')
ok(ve(.0015, [.001]*3, [.001, .002], [.0001, .001], .003, [.002, .004]) == 'SIN CONCLUSIÓN' and ve(.004, [.009, .004, -.001], [.003, .005], [.002, .004], .003, [.002, .004]) == 'SIN CONCLUSIÓN' and ve(.0005, [.0004]*3, [.0003, .0008], [-.0004, .0001], .0015, [.001, .002]) == 'SIN CONCLUSIÓN', 'los casos intermedios quedan sin conclusión'); print('PRUEBAS', k, 'correctas')
