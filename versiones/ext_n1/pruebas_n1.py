"""Comprobaciones tecnicas de N1 antes de sellar. No entrena; datos sinteticos con semillas de humo."""
import sys, time; sys.path[:0] = ['C:/tscmp/ext_n1', 'C:/tscmp/ext_ctx']
import numpy as np, torch, red_n1 as N, generador_ctx as G, tialif_2h as T2
torch.set_num_threads(4); X, y, reg, J, lat = G.generar(4000, 1); q = np.quantile(X[:, -1].astype(np.float64), np.linspace(.01, .99, 9), axis=0).T.astype(np.float32); X, Y = torch.from_numpy(X), torch.from_numpy(y)
def red(s=1, cal=True):
    torch.manual_seed(s); r = N.RedN1(q); cal and r.calibrar(X[:1024]); return r
ok = lambda n, c, *v: print(('OK   ' if c else 'FALLA'), n, *v)
r = red(); x = X[1024:1536]; o = r(x, audit=True); ok('parametros 11189', sum(p.numel() for p in r.parameters()) == 11189, sum(p.numel() for p in r.parameters()))
n = T2.TSLIF(1, vth=-2.0); I = torch.randn(200, 80)*2; a = n(I[..., None].expand(-1, -1, 6)); b = N.tslif(I[..., None].expand(-1, -1, 6), **N.ENC); ok('codificador = neurona del diagnostico P8', torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
ok('z - z0 = suma de aportes', float((o['z'] - o['z0'] - o['contributions'].sum(-1)).abs().max()) < 1e-5); ok('atencion suma 1', float((o['attention'].sum(-1) - 1).abs().max()) < 1e-5)
x2 = x.clone(); x2[:, :31] = X[1536:2048, :31]; o2 = r(x2, audit=True); ok('z0 no ve la historia', bool(torch.equal(o['z0'], o2['z0']))); ok('la historia si cambia z', float((o['z'] - o2['z']).abs().mean()) > 1e-4, '%.3f' % float((o['z'] - o2['z']).abs().mean()))
ok('independiente del lote', float((r(x)[:3] - r(x[:3])).abs().max()) < 1e-5); E, P, L, md, ms, bs, bv = r.capas(x); ok('todas las espigas son 0/1', all(set(t.unique().tolist()) <= {0., 1.} for t in (E, P, L, md, ms, bs, o['gates'])))
p = x.clone(); p[:, 10] = 3*torch.randn(512, 10); md2 = r.capas(p)[3]; ok('memoria causal (no cambia antes del segundo tocado)', torch.equal(md[:, :10], md2[:, :10]) and not torch.equal(md[:, 10:], md2[:, 10:])); ok('memoria persiste al segundo siguiente', not torch.equal(md[:, 11], md2[:, 11]))
l = N.perdida_n1(r, x[:128], Y[1024:1152]); l.backward(); g = {k: float(v.grad.abs().sum()) for k, v in r.named_parameters()}; ok('todo parametro con gradiente', min(g.values()) > 0, 'min', min(g, key=g.get), '%.1e' % min(g.values()))
for k, v in r.named_parameters(): print('   grad', k, tuple(v.shape), '%.2e' % float(v.grad.norm()))
for k, v in o['tasas'].items(): print('   tasa', k, 'media %.2f min %.2f max %.2f' % (float(v.mean()), float(v.min()), float(v.max())), '| canales <0,01:', int((v < .01).sum()), '>0,99:', int((v > .99).sum()))
print('   atencion: peso maximo medio por cabeza', o['attention'].max(-1).values.mean(0).tolist(), '| desv z0 %.3f desv delta %.3f' % (float(o['z0'].std()), float(o['delta'].std())), '| compuerta abierta', float(o['gates'].mean()))
def paso(): N.perdida_n1(r, x[:64], Y[1024:1088]).backward()
paso(); t = time.time(); [paso() for _ in range(5)]; print('ms por paso de 64 (4 hilos, con A1R corriendo): %.0f' % ((time.time() - t)/5*1e3))
