"""Pruebas sin etiquetas reales. Ninguna usa resultados."""
import sys, os; os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy'); sys.path[:0] = ['C:/tscmp/ext_neurona', 'C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_ctx']
import numpy as np, torch; torch.set_num_threads(4)
import redes_neurona as RN, red_micro as RM, evaluar_tiempo as V, evaluar_neurona as E
D = V.datos('c3'); f = np.sort(np.random.default_rng(6).choice(D.ft, 512, replace=False)); x, xf, _ = D.lote(f); k = 0
def ok(c, t): global k; assert c, t; k += 1; print('OK', t)
def red(n, s=201): torch.manual_seed(s); r = RM.CATALOGO[n](D.q9); r.calibrar2(x, xf); return r.eval()
N = {n: red(n) for n in ('RG', 'RG-S', 'RG-LIF', 'RG-S-LIF')}; ok(all(sum(p.numel() for p in N[n].parameters()) == v for n, v in RN.NPAR.items()), 'parámetros previstos')
for u in ('RG', 'RG-S'): ok(all(torch.equal(p, q) for (a, p), (_, q) in zip(N[u].named_parameters(), N[u + '-LIF'].named_parameters()) if not a.startswith(('w1', 'w2'))), f'{u}: mismos pesos iniciales con la misma semilla, salvo la calibración')
with torch.no_grad():
    s = {n: r(x, xf) for n, r in N.items()}; ok(not torch.allclose(s['RG'], s['RG-LIF']) and not torch.allclose(s['RG-S'], s['RG-S-LIF']), 'la salida cambia al cambiar la neurona'); ok(torch.equal(red('RG')(x, xf), s['RG']) and RN.RE.rtslif is RN._ORIG, 'RG no se altera y la función original queda restaurada')
    for n in RN.NPAR:
        r = red(n); a = r(x, xf)
        for m in (r.ls, r.lr): h = m.U.shape[0]; m.rho_s += 2.; m.U[:, h:] += 5.; m.Ug[:, h:] += 5.
        ok(torch.equal(a, r(x, xf)), f'{n}: ni el umbral del soma ni sus conexiones influyen')
        r = red(n); m = r.ls; I, G = m.wi(x), m.wg(x); h = lambda v: .02 + .48*torch.sigmoid(v); T1, T2 = h(m.rho_d), h(m.rho_s); O = RN.lif(I, G, m.U, m.Ug, m.l0, T1, T2); d, sp, e = torch.zeros(len(x), 40), torch.zeros(len(x), 40), 0.
        for t in range(32):                                                              # la misma LIF escrita aparte, con un solo valor por neurona
            it = I[:, t] + sp @ m.U[:, :40].t(); aj = torch.sigmoid(m.l0 + G[:, t] + sp @ m.Ug[:, :40].t()); d = aj*d + (1 - aj)*(it - .5*T1*sp); sp = (d >= T1).float(); e = max(e, float((d - O[0][:, t]).abs().max()))
        ok(e < 1e-4, f'{n}: coincide con una LIF escrita aparte')
        ok(torch.equal(O[0], O[1]) and torch.equal(O[2], O[3]), f'{n}: las dos salidas son la misma dendrita')
    x2, xf2 = x.clone(), xf.clone(); x2[:, :-1] = torch.randn_like(x2[:, :-1]); xf2[:, :-1] = torch.randn_like(xf2[:, :-1]); ok(all(not torch.allclose(N[n](x2, xf2), s[n]) for n in N), 'las cuatro ven el pasado')
    z = red('RG-LIF').ls; i2 = z.wi(x).clone(); i2[:, 20:] += 9.; h = lambda v: .02 + .48*torch.sigmoid(v); a, b = (RN.lif(i, z.wg(x), z.U, z.Ug, z.l0, h(z.rho_d), h(z.rho_s)) for i in (z.wi(x), i2)); ok(all(torch.equal(p[:, :20], q[:, :20]) for p, q in zip(a, b)), 'LIF: cambiar pasos posteriores no altera los anteriores')
c = lambda m, s, i: {'media': m, 'por_semilla': s, 'ic97_5': i}; neg = lambda v: c(-v['media'], [-u for u in v['por_semilla']], [-v['ic97_5'][1], -v['ic97_5'][0]])
gr, pe, ce, du = c(.0009, [.0008, .0009, .001], [.0005, .0013]), c(.0002, [.0001, .0002, .0003], [.0001, .0003]), c(.0001, [-.0001, .0002, .0002], [-.0002, .0004]), c(.0006, [-.0001, .0009, .001], [-.0001, .0013])
ok([E.neurona(v) for v in (gr, neg(gr), pe, ce, du)] == ['TS-LIF RINDE MÁS', 'LIF RINDE MÁS', 'PRÁCTICAMENTE IGUAL', 'PRÁCTICAMENTE IGUAL', 'SIN CONCLUSIÓN'], 'veredictos de la neurona')
ok([E.atencion(v) for v in (gr, neg(pe), ce, du)] == ['AYUDA MÁS CON TS-LIF', 'AYUDA MÁS CON LIF', 'PRÁCTICAMENTE IGUAL', 'SIN CONCLUSIÓN'] and E.frase_b(pe).endswith('muy pequeña') and not E.frase_b(gr).endswith('muy pequeña'), 'veredictos de la atención según la neurona'); print('PRUEBAS', k, 'correctas')
