"""Las tres redes de la tesis (A = A0 con atencion, S = base TS-LIF, Sp = control) con los datos de RG. Ejecuta src/todos_los_dias.py (su entrenador original, sin editarlo): misma receta, semillas, lotes, filas de parada y perdida.
Solo cambia: (1) cada posicion (un segundo) recibe 161 canales en vez de 10: los 21 de RG (los 10 de la tesis con su escalado original) y los diez tramos de 100 ms de ese segundo (10 x 14). Las 32 posiciones cubren 32 s, asi que contiene todo lo que ve RG (32 s y los ultimos 3,2 s a 100 ms) y algo mas; (2) carga solo hasta el 13/01/2024: la prueba congelada no se abre; (3) carpeta de salida.
Uso: tesis100.py <A|S|Sp> <semilla> [hilos] ; HUMO=1 hace una epoca corta aparte."""
import sys, os; sys.path[:0] = ['C:/tscmp/ext_r77_pg1', 'C:/tscmp/ext_r53_r54', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
F, HUMO = 'C:/tscmp/src/todos_los_dias.py', bool(os.environ.get('HUMO')); SALIDA = 'C:/tscmp/out/ext_tesis100' + ('_humo' if HUMO else ''); s = open(F, encoding='utf-8').read()
def r(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
r("OUT = 'C:/tscmp/out/todos'", f"OUT = '{SALIDA}'")
r("if modo == 'entrenar':\n", '''if modo == 'entrenar':
    import entrenar_r77 as E100
    PQ = 'C:/datos_tslif/micro_prep'; X21, FI, KF = np.load(PQ + '/X21.npy', mmap_mode='r'), np.load(PQ + '/fino2.npy', mmap_mode='r'), np.load(PQ + '/filas_fin.npz')['kf']; _h = BZ.hacer_red; BZ.hacer_red = lambda b, T_: _h(b, T_, 161); _v = TM.ventanas
    def cargar_todo(): return (*E100.cargar(), None)
    def _ventanas(X, fin, T_):
        w = np.asarray(fin)[:, None] + np.arange(-T_ + 1, 1)[None]; return torch.from_numpy(np.concatenate([X[w], np.asarray(X21[w])[..., 10:], np.asarray(FI[KF[w][..., None] + np.arange(-9, 1)]).reshape(*w.shape, 140).astype(np.float32)], -1))
    TM.ventanas = _ventanas
    def _mismo(a, b, mu, sd):                                                            # mismos valores al deshacer cada escalado (fuera del recorte a +-10)
        z = np.load(PQ + '/filas.npz'); d = np.abs((a*sd + mu) - (b*z['sd'] + z['mu']))/sd; d[(np.abs(a) > 9.9) | (np.abs(b) > 9.9)] = 0; print('diferencia maxima al deshacer el escalado', d.max(0).round(6), flush=True); return d.max() < 1e-3
''')
r("Yt, Mt = torch.from_numpy(S['Y'])", "assert len(X21) == len(X) == len(KF) and _mismo(X[fv], np.asarray(X21[fv])[:, :10], mu, sd) and np.isfinite(_ventanas(X, fv, T).numpy()).all(), 'panel distinto'; assert np.array_equal(fv, np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy')); Yt, Mt = torch.from_numpy(S['Y'])")
r("        red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False)", "        if os.path.exists(OUT + '/STOP_ALL'): log('DETENIDA_POR_STOP (reanudable)'); sys.exit(6)\n        red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False)")
if HUMO: r("nv = int(P['ventanas'])", "nv = 128*24; TOPE = 1")
sys.argv = [F, 'entrenar', *sys.argv[1:]]; exec(compile(s, F, 'exec'), {'__name__': '__main__', '__file__': F})
