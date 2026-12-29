"""Comprobaciones tecnicas de CS antes de sellar. No entrena; datos sinteticos con semillas de humo. Termina con codigo 1 si algo falla."""
import sys, time, math; sys.path[:0] = ['C:/tscmp/ext_cs']
import numpy as np, torch, torch.nn as nn, red_cs as S, red_ctx as R, red_n1 as N, generador_ctx as G, tialif_2h as T2
torch.set_num_threads(4); X, y, reg, J, lat = G.generar(4000, 1); q = np.quantile(X[:, -1].astype(np.float64), np.linspace(.01, .99, 9), axis=0, method='linear').T.astype(np.float32); q5 = np.quantile(X[:, -1].astype(np.float64), [0, .25, .5, .75, 1], axis=0).T.astype(np.float32); X, Y = torch.from_numpy(X), torch.from_numpy(y); F_ = []
def red(b='CS', s=1, cal=True):
    torch.manual_seed(s); r = S.hacer(b, q); cal and r.calibrar(X[:2048, -1]); return r
def ok(n, c, *v): print(('OK   ' if c else 'FALLA'), n, *v); c or F_.append(n)
R3 = {b: red(b) for b in S.MODOS}
for b, r in R3.items(): k = sum(p.numel() for p in r.parameters()); ok(f'parametros {b} = {S.PARAMETROS[b]}', k == S.PARAMETROS[b], k)
a = {b: r.state_dict() for b, r in R3.items()}; ok('los tres modos comparten los pesos comunes', all(torch.equal(a['CS'][k], a[b][k]) for b in ('CS-R', 'CS-B') for k in a['CS'] if k in a[b] and k != 'rpb'))
r = R3['CS']; x = X[2048:2560]; mods = {type(m).__name__ for m in r.modules()}; ok('sin capas GELU, ReLU ni LayerNorm', mods <= {'RedCS', 'Linear'}, mods)
n = T2.TSLIF(1, vth=-2.0); I = torch.randn(200, 80)*2; u, v = n(I[..., None].expand(-1, -1, 6)), N.tslif(I[..., None].expand(-1, -1, 6), **N.ENC); ok('codificador = neurona del diagnostico P8', torch.equal(u[0], v[0]) and torch.equal(u[1], v[1]))
torch.manual_seed(5); n1 = N.RedN1(q); ok('codificador = el de N1', torch.equal(n1.codificar(x[:, -1]), r.codificar(x[:, -1])))
for b, m in (('CS', 'dinamico'), ('CS-R', 'retardo')):                                       # memoria y atencion identicas a las de CTX con los mismos pesos
    c = R.TSLIFCTX(q5, modo=m); s = c.state_dict(); com = [k for k in s if k.split('.')[0] in ('in_proj', 'ad', 'gd', 'rho_d', 'rho_s', 'wv', 'wq', 'wk', 'rpb')]; c.load_state_dict({k: (a[b][k] if k in com else s[k]) for k in s})
    with torch.no_grad(): dc, dr = c.memoria(x[:, :-1]), R3[b].memoria(x[:, :-1]); ac, ar = c.atencion(x[:, -1], *dc), R3[b].atencion(x[:, -1], *dr)
    ok(f'memoria y atencion de {b} = CTX {m}', all(torch.equal(i, j) for i, j in zip(dc + ac, dr + ar)), len(com), 'tensores')
for b, r in R3.items():
    with torch.no_grad(): o = r(x, audit=True); x2 = x.clone(); x2[:, :31] = X[2560:3072, :31]; o2 = r(x2, audit=True); E, P1, P2 = r.codificar(x[:, -1]), *r._esp[1:]
    ok(f'{b}: z - z0 = suma de aportes', float((o['z'] - o['z0'] - o['contributions'].sum(-1)).abs().max()) < 1e-5); A = o['attention']; ok(f'{b}: atencion suma 1', float((A.sum(-1) - 1).abs().max()) < 1e-5)
    ok(f'{b}: z0 no ve la historia y z si', bool(torch.equal(o['z0'], o2['z0'])) and float((o['z'] - o2['z']).abs().mean()) > 1e-4); ok(f'{b}: independiente del lote', float((r(x)[:3] - r(x[:3])).abs().max()) < 1e-5)
    ok(f'{b}: espigas del presente 0/1', all(set(t.unique().tolist()) <= {0., 1.} for t in (E, P1, P2))); M = o['spikes']*24; ok(f'{b}: espigas de memoria binarias (niveles k/24)', float((M - M.round()).abs().max()) < 1e-3)
    l = S.perdida_cs(r, x[:128], Y[2048:2176]); r.zero_grad(); l.backward(); g = {k: float(p.grad.abs().sum()) for k, p in r.named_parameters()}; ok(f'{b}: gradiente finito y no nulo en todo parametro', all(math.isfinite(v) and v > 0 for v in g.values()), 'min', min(g, key=g.get), '%.1e' % min(g.values()))
    for k, v in o['tasas'].items(): print('      tasa', k, 'media %.2f min %.2f max %.2f' % (float(v.mean()), float(v.min()), float(v.max())), '| mudas <0,01:', int((v < .01).sum()), 'saturadas >0,99:', int((v > .99).sum()))
    print('      desv z0 %.3f desv delta %.3f lambda media %.3f' % (float(o['z0'].std()), float(o['delta'].std()), float(o['lambda'].mean())))
r = R3['CS']; p = x[:, :-1].clone(); p[:, 10] = 3*torch.randn(512, 10); d1, d2 = r.memoria(x[:, :-1])[0], r.memoria(p)[0]; ok('memoria causal y persistente', torch.equal(d1[:, :10], d2[:, :10]) and not torch.equal(d1[:, 10], d2[:, 10]) and not torch.equal(d1[:, 11], d2[:, 11]))
ok('intervencion uniforme = atencion uniforme', torch.allclose(r(x, pesos='uniformes', audit=True)['context'], r.wv(torch.cat(r.memoria(x[:, :-1])[:2], -1)).mean(1), atol=1e-6)); ok('intervencion lambda', bool((r(x, lam=.3, audit=True)['lambda'] == .3).all() or torch.allclose(r(x, lam=.3, audit=True)['lambda'], torch.tensor(.3))))
s1 = red(cal=False); s2 = red(); dif = [k for k in s1.state_dict() if not torch.equal(s1.state_dict()[k], s2.state_dict()[k])]; ok('la calibracion solo cambia los sesgos de w1 y w2', dif == ['w1.bias', 'w2.bias'], dif)
c = R.TSLIFCTX(q5); xb, yb = X[:128], Y[:128]
def vel(f, n=6): f(); t = time.time(); [f() for _ in range(n)]; return (time.time() - t)/n*1e3
print('ms por lote de 128 (4 hilos, A1R en marcha): CS %.0f | CTX %.0f' % (vel(lambda: S.perdida_cs(r, xb, yb).backward()), vel(lambda: R.perdida_ctx(c, xb, yb, 1., 1.).backward()))); print('RESULTADO', 'TODO OK' if not F_ else f'FALLAN {F_}'); sys.exit(bool(F_))
