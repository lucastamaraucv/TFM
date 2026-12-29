"""Pruebas sin etiquetas reales. Ninguna usa resultados."""
import sys, os; os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy'); sys.path[:0] = ['C:/tscmp/ext_dudas', 'C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_ctx']
import numpy as np, torch; torch.set_num_threads(4)
import redes_dudas as RD, sin_memoria as SM, red_micro as RM, evaluar_tiempo as V, evaluar_dudas as E, monedas_sin_elegir as MO
D = V.datos('c3'); f = np.sort(np.random.default_rng(6).choice(D.ft, 512, replace=False)); x, xf, _ = D.lote(f); k = 0
def ok(c, t): global k; assert c, t; k += 1; print('OK', t)
def red(n, s=201): torch.manual_seed(s); r = RM.CATALOGO[n](D.q9); r.calibrar2(x, xf); return r.eval()
N = {n: red(n) for n in ('RG', 'RG-Sp', 'RG-R', 'RG-SM', 'RG-Sp-SM', 'RG-R-SM')}; par = lambda r: sum(p.numel() for p in r.parameters())
ok(all(par(N[n]) == v for n, v in RD.NPAR.items()) and par(N['RG-Sp']) == 57803, 'parámetros previstos')
for u in ('RG-Sp', 'RG-R'): ok(all(torch.equal(p, q) for (a, p), (_, q) in zip(red(u).named_parameters(), red(u + '-SM').named_parameters()) if not a.endswith('l0') and not a.startswith(('w1', 'w2'))), f'{u}: mismos pesos iniciales con la misma semilla, salvo el olvido y la calibración')
ok(all(float(N[n].ls.l0.abs().max()) == 0 == float(N[n].lr.l0.abs().max()) for n in ('RG-SM', 'RG-Sp-SM', 'RG-R-SM')), 'el olvido inicial es la mitad en las tres redes sin memoria')
x2, xf2 = x.clone(), xf.clone(); x2[:, :-1] = torch.randn_like(x2[:, :-1]); xf2[:, :-1] = torch.randn_like(xf2[:, :-1])
with torch.no_grad():
    s = {n: (r(x, xf), r(x2, xf2)) for n, r in N.items()}; ok(torch.equal(*s['RG-Sp-SM']), 'control sin memoria: cambiar el pasado no cambia nada'); ok(all(not torch.allclose(*s[n]) for n in N if n != 'RG-Sp-SM'), 'las demás sí ven el pasado')
    w = [N['RG-R-SM'](u, v, audit=True)['a_s'] for u, v in ((x, xf), (x2, xf2))]; ok(torch.equal(*w) and w[0].ndim == 2 and torch.allclose(w[0].sum(-1), torch.ones(1)), 'pesos fijos: iguales para todos los ejemplos y suman uno')
    w = N['RG-SM'](x, xf, audit=True)['a_s']; ok(w.ndim == 3 and float((w[0] - w[1]).abs().max()) > 1e-3, 'con atención, los pesos cambian de un ejemplo a otro')
    r = N['RG-R-SM'].ls; h = lambda v: .02 + .48*torch.sigmoid(v); est = lambda u: SM.paso_suelto(r.wi(u), r.wg(u), r.U, r.Ug, r.l0, h(r.rho_d), h(r.rho_s)); e2 = x.clone(); e2[:, 7] += 1.; A, C = est(x), est(e2); otros = [t for t in range(32) if t != 7]; ok(all(torch.equal(p[:, otros], q[:, otros]) for p, q in zip(A, C)), 'pesos fijos sin memoria: cambiar un paso solo cambia ese paso')
    ok(SM.RE.rtslif is SM._ORIG, 'la función original queda restaurada')
    r = red('RG'); a = r(x, xf); L = r.ls; L.cambio, L.suma = None, None; L.forward = MO.capa.__get__(L); ok(torch.allclose(a, r(x, xf), atol=1e-5), 'monedas: la copia de la capa da lo mismo que la original'); L.cambio = torch.full((4, 32), 1/32); ok(not torch.allclose(a, r(x, xf), atol=1e-4), 'monedas: cambiar los pesos cambia la salida')
c = lambda m, s, i: {'media': m, 'por_semilla': s, 'ic97_5': i}; si, no1, no2, no3 = c(.0006, [.0004, .0006, .0008], [.0002, .001]), c(.0004, [.0003, .0004, .0005], [.0002, .0006]), c(.002, [-.0001, .003, .0031], [.001, .003]), c(.0006, [.0004, .0006, .0008], [-.0001, .0012])
ok([E.veredicto(*v) for v in ((si, si), (si, no1), (no2, no3), (no1, si))] == ['GANA A LAS DOS', 'GANA SOLO AL CONTROL', 'NO GANA A NINGUNA', 'SIN CONCLUSIÓN'] and not any(E.gana(v) for v in (no1, no2, no3)), 'los cuatro veredictos y los tres motivos para no ganar')
ok(MO.usa([.7]*5, [.3, .3, .35, .1, .6]) and not MO.usa([.7]*5, [.3, .3, .36, .1, .6]), 'regla de las monedas'); print('PRUEBAS', k, 'correctas')
