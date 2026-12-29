"""Sin etiquetas: cuánto disparan las neuronas de las memorias, sin entrenar, con entradas del entrenamiento de c3."""
import sys, os; os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy'); sys.path[:0] = ['C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_ctx']
import numpy as np, torch; torch.set_num_threads(2)
import sin_memoria as SM, red_micro as RM, evaluar_tiempo as V
D = V.datos('c3'); f = np.sort(np.random.default_rng(5).choice(D.ft, 2048, replace=False)); x, xf, _ = D.lote(f)
for nom, haz in (('RG con memoria', lambda q: RM.CATALOGO['RG'](q)), ('sin memoria, olvido original', lambda q: SM.quitar(RM.CATALOGO['RG'](q), False)), ('sin memoria, olvido a la mitad', RM.CATALOGO['RG-SM'])):
    torch.manual_seed(201); r = haz(D.q9); r.calibrar2(x, xf); g = {}
    for k, m in (('1s', r.ls), ('100ms', r.lr)):
        orig = SM.RE.rtslif; cap = {}
        def esp(*a, _o=(SM.paso_suelto if isinstance(m, SM._Sin) else SM._ORIG)): o = _o(*a); cap['o'] = o; return o
        SM.RE.rtslif = esp
        with torch.no_grad():
            I = m.wi(x if k == '1s' else xf); G = m.wg(x if k == '1s' else xf); h = lambda v: .02 + .48*torch.sigmoid(v); _, _, sd, ss, a = esp(I, G, m.U, m.Ug, m.l0, h(m.rho_d), h(m.rho_s))
        SM.RE.rtslif = orig; g[k] = [f'dendrita {float(sd.mean()):.3f} (grupos por ritmo {[round(float(v), 3) for v in sd.mean((0, 1)).view(4, -1).mean(1)]})', f'soma {float(ss.mean()):.3f}', f'olvido {float(a.mean()):.2f}']
    print(nom, *[f'\n   {k}: {v}' for k, v in g.items()])
