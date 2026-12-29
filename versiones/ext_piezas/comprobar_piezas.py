"""Comprobación independiente: cada pieza se anula de OTRA forma (cambiando los pesos de la red o sus entradas y usando el forward original) y se compara fila a fila con piezas.adelante. No mira etiquetas ni AUC."""
import sys, copy; sys.path.insert(0, 'C:/tscmp/ext_piezas'); import piezas as Z, numpy as np, torch; V, RE = Z.V, Z.RE
D = V.datos('c3'); D.ne1 = 21; rng = np.random.default_rng(77); ent, f = np.sort(rng.choice(D.ft, 1500, replace=False)), np.sort(rng.choice(D.fm, 1500, replace=False)); peor = {}
class Con(torch.nn.Module):
    """Envuelve una memoria y sustituye lo que devuelve."""
    def __init__(s, m, lec=None, est=None): super().__init__(); s.m, s.lec, s.est = m, lec, est
    def __getattr__(s, k):
        try: return super().__getattr__(k)
        except AttributeError: return getattr(super().__getattr__('m'), k)
    def forward(s, x, q): r, W, e = s.m(x, q); return r if s.lec is None else s.lec.expand_as(r), W, e if s.est is None else s.est.expand_as(e)
class Suma(torch.nn.Module):
    def __init__(s, m, c): super().__init__(); s.m, s.c = m, c
    def forward(s, x): return s.m(x) + s.c
def cambia(r, k, M):
    r = copy.deepcopy(r); A = (('s', 'ls'), ('r', 'lr'))
    if k == 'correccion': r.us.weight.zero_(); r.us.bias.zero_(); r.ur.weight.zero_(); r.ur.bias.zero_()
    elif k.startswith('atencion'):
        for t, n in A:
            if k == 'atencion_1s_igual' and t == 'r' or k == 'atencion_100ms_igual' and t == 's': continue
            getattr(r, n).wq.weight.zero_()
            if k != 'atencion_sin_contenido': getattr(r, n).rpb.zero_()
    elif k == 'compuertas_fijas':
        for c, l in ((r.cs, 'l1'), (r.cr, 'l2')): c.weight.zero_(); c.bias.fill_(float(torch.logit(M[l])))
    elif k == 'memoria_al_presente': r.w1.bias += M['ent'][0]; r.wc.weight.zero_()
    elif k == 'recurrencia':
        for t, n in A: m = getattr(r, n); m.wi, m.wg = Suma(m.wi, M[t + 'Us']), Suma(m.wg, M[t + 'Ugs']); m.U.zero_(); m.Ug.zero_()
    elif k == 'olvido_fijo':
        for t, n in A: m = getattr(r, n); m.wg.weight.zero_(); m.wg.bias.zero_(); m.Ug.zero_(); m.l0.copy_(torch.logit(M[t + 'a']))
    elif k in ('memoria_1s', 'memoria_100ms', 'dos_memorias', 'ultimo_estado', 'lectura_atencion'):
        for t, n in A:
            if k == 'memoria_1s' and t == 'r' or k == 'memoria_100ms' and t == 's': continue
            setattr(r, n, Con(getattr(r, n), None if k == 'ultimo_estado' else M['r' + t], None if k == 'lectura_atencion' else M['e' + t]))
    elif k == 'presente': n = M['E'].shape[-1]; e = M['E'][0, 0]; r.w1.bias += r.w1.weight @ e; r.w1.weight.zero_(); r.lec.bias += r.lec.weight[:, :n] @ e; r.lec.weight[:, :n] = 0
    elif k in ('dendrita', 'soma'):
        for t, n in A:
            m = getattr(r, n); N = m.U.shape[0]; s = slice(0, N) if k == 'dendrita' else slice(N, 2*N); med = M[t + ('D' if k == 'dendrita' else 'V')][0]      # D se cambia en la salida de rtslif
            m.med, m.cual = med, 0 if k == 'dendrita' else 1
    return r
def corre(r, k, X, xf, M):
    if k == 'datos_100ms': xf = M['xf'].expand_as(xf)
    if k == 'once_rasgos': X = X.clone(); X[..., 10:] = M['X11']
    if k in ('dendrita', 'soma'):
        o, i, orden = RE.rtslif, 0 if k == 'dendrita' else 1, [r.ls, r.lr]; it = iter(orden)
        def falsa(*a): m = next(it); s = list(o(*a)); s[i] = m.med.expand_as(s[i]); return tuple(s)
        RE.rtslif = falsa
        try: return r(X, xf)
        finally: RE.rtslif = o
    return r(X, xf)
with torch.inference_mode():
    a, b = D.lote(ent)[:2], D.lote(f)[:2]
    for s in Z.SEM:
        r = V.RM.CATALOGO['RG'](D.q9); r.load_state_dict(torch.load(f'C:/tscmp/out/ext_rg_tiempo/c3_RG_s{s}.pt'), strict=True); r.eval(); M = {}; Z.adelante(r, *a, G=M)
        for k in Z.PIEZAS:
            if k in ('segunda_capa', 'potenciales_presente'): continue
            u, v = Z.adelante(r, *b, k, M), corre(cambia(r, k, M), k, *b, M); d = u - v; peor.setdefault(k, []).append(float((d - d.mean()).abs().max()))      # una constante no cambia el AUC
for k, v in peor.items(): print(f'{k:24s}', ' '.join(f'{x:.1e}' for x in v))
assert max(max(v) for v in peor.values()) < 1e-3; print('COINCIDEN', len(peor), 'de', len(Z.PIEZAS), 'piezas; sin comprobar así: segunda_capa y potenciales_presente')
