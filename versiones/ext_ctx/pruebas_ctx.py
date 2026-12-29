"""Comprobaciones tecnicas de TS-LIF-CTX antes de sellar. No entrena; datos sinteticos."""
import time, math, numpy as np, torch, torch.nn.functional as F, red_ctx as R, generador_ctx as G
torch.set_num_threads(4); torch.manual_seed(0); X, y, reg, J, lat = G.generar(4000, 1); q = np.quantile(X[:, -1].astype(np.float64), [0, .25, .5, .75, 1], axis=0).T.astype(np.float32)
def red(s=1, **k): torch.manual_seed(s); return R.TSLIFCTX(q, **k)
X = torch.from_numpy(X); Y = torch.from_numpy(y); ok = lambda n, c, *v: print(('OK   ' if c else 'FALLA'), n, *v)
for k in ({}, {'modo': 'retardo'}, {'lambda_fija': True}, {'persistente': False}, {'espigas': False}): print(k or 'CTX', sum(p.numel() for p in red(**k).parameters()))
r = red().eval(); x = X[:256]; o = r(x, audit=True)
ok('parametros 10892', sum(p.numel() for p in r.parameters()) == 10892); ok('control 10892', sum(p.numel() for p in red(modo='retardo').parameters()) == 10892)
ok('z - z0 = suma de aportes', float((o['z']-o['z0']-o['contributions'].sum(-1)).abs().max()) < 1e-5); ok('atencion suma 1', float((o['attention'].sum(-1)-1).abs().max()) < 1e-6)
x2 = x.clone(); x2[:, :31] += 5; o2 = r(x2, audit=True); ok('z0 no ve la historia', bool(torch.equal(o['z0'], o2['z0']))); ok('la historia si cambia z', float((o['z']-o2['z']).abs().mean()) > 1e-4)
ok('independiente del lote', float((r(x)[:1]-r(x[:1])).abs().max()) < 1e-5); E = o['spikes']; ok('espigas binarias (niveles k/6)', float((E*24-(E*24).round()).abs().max()) < 1e-4)
rr = red(modo='retardo'); a, b = red().state_dict(), rr.state_dict(); ok('pesos comunes iguales al control', all(torch.equal(a[k], b[k]) for k in a if k in b and k != 'rpb'))
r.train(); l = R.perdida_ctx(r, X[:128], Y[:128], 1., 1.); l.backward(); g = {n: float(p.grad.abs().sum()) for n, p in r.named_parameters()}; ok('todo parametro con gradiente', min(g.values()) > 0, 'min', min(g, key=g.get), '%.1e' % min(g.values()))
# dinamica: fidelidad de memoria y tasa por velocidad con entrada estandar
with torch.no_grad():
    r = red().eval(); z = torch.randn(512, 31, 10); I = r.in_proj(z); D, V, E = r.memoria(z); rs = r.ad ** 6; m = torch.zeros(512, 32); M = []
    for t in range(31): m = rs*m + (1-rs)*I[:, t]; M.append(m)
    M = torch.stack(M, 1)[:, 16:]; d = D[:, 16:]
    for k, s in enumerate((1, 2, 4, 8)):
        c = slice(8*k, 8*k+8); p = d[..., c].flatten(); w = M[..., c].flatten(); print(f'  semivida {s} s: R2 con memoria ideal {float(torch.corrcoef(torch.stack([p, w]))[0,1]**2):.3f} | desv D {float(p.std()):.3f} | tasa E {float(E[..., c].mean()):.2f}')
def vel(f, n=6): f(); t = time.time(); [f() for _ in range(n)]; return (time.time()-t)/n*1e3
import sys; sys.path[:0] = ['C:/tscmp/ext_r43']; import variantes_r43 as V, comparadores as CP
xb, yb = X[:128], Y[:128]; r = red(); A = V.hacer_red('A1'); L = CP.hacer_comparador('LSTM')
print('ms/lote: CTX %.0f | A1 %.0f | LSTM %.0f' % (vel(lambda: R.perdida_ctx(r, xb, yb, 1., 1.).backward()), vel(lambda: A.todo(xb)[0].sum().backward()), vel(lambda: L(xb).sum().backward())))
# techo teorico del sintetico
XX, y, reg, J, lat = G.generar(200000, 2); s = np.where(reg == 2, 0, lat); from scipy.stats import rankdata
rk = rankdata(s); n = y.sum(); print('AUC ideal %.4f | acierto por regimen' % ((rk[y == 1].sum()-n*(n+1)/2)/(n*(len(y)-n))), [round(float(((lat > 0) == (y > 0))[reg == k].mean()), 3) for k in range(3)])
