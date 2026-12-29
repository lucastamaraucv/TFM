"""Pruebas de puntuar_rg.py. Solo usa días de 2023 y datos inventados: nunca los días de la prueba.
  pruebas_rg.py            todo (unos minutos)
  pruebas_rg.py rapidas    sin las comparaciones con las redes entrenadas"""
import redes_congeladas as R
import contextlib, datetime as dt, io, itertools, json, os, shutil, sqlite3, sys, tempfile, time
import numpy as np
import entradas_rg as E, escribir_huellas as H, fabricar_dias as F, puntuar_rg as P, reglas_rg as G

n_ok, TMP = 0, tempfile.mkdtemp(prefix='pruebas_', dir='C:/tscmp/puntuador_rg').replace('\\', '/'); rng = np.random.default_rng(5)


def bien(condicion, que):
    global n_ok
    assert condicion, 'FALLA: ' + que
    n_ok += 1; print(f'{n_ok:3}  {que}', flush=True)


def niega(f, texto, que):
    try:
        with contextlib.redirect_stdout(io.StringIO()): f()
    except (SystemExit, AssertionError, RuntimeError) as e: return bien(texto in str(e), f'{que} [{str(e)[:80]}]')
    bien(False, que)


# ---------------------------------------------------------------- 1. reglas: fechas, filas, AUC, remuestreo y decisiones
def reglas():
    D = G.dias_posibles(); bien((len(D), D[0], D[-1]) == (22, '2026-12-25', '2027-01-15'), '22 días posibles, del 25/12 al 15/01')
    u = lambda *x: dt.datetime(*x, tzinfo=dt.timezone.utc); bien(not G.ya_se_puede_abrir(u(2027, 1, 15, 23, 59, 59)) and G.ya_se_puede_abrir(u(2027, 1, 16)), 'se abre justo desde el 16/01 00:00 UTC')
    peru = dt.timezone(dt.timedelta(hours=-5)); bien(G.ya_se_puede_abrir(dt.datetime(2027, 1, 15, 19, tzinfo=peru)) and not G.ya_se_puede_abrir(dt.datetime(2027, 1, 15, 18, 59, tzinfo=peru)), 'equivale a las 19:00 del 15/01 en Perú')
    o = np.zeros(G.SEG_DIA, bool); o[:77_760] = True; bien(G.bastan_los_segundos(o) and not G.bastan_los_segundos(o[1:]), '77 760 segundos bastan y 77 759 no')

    def base(): return {k: np.ones(G.SEG_DIA, bool) for k in ('unico', 'ok', 'finito', 'valido1')} | {'d1': np.ones(G.SEG_DIA)}
    g, m = G.filas_elegibles(**base()); bien(g[0] == 31 and g[-1] == G.SEG_DIA - 2 and len(g) == G.SEG_DIA - 32, 'día completo: de la fila 31 a la penúltima, sin cruzar el día')
    for campo in ('unico', 'ok', 'finito'):
        b = base(); b[campo][1000] = False; g, _ = G.filas_elegibles(**b); fuera = set(range(31, G.SEG_DIA - 1)) - set(g.tolist())
        bien(fuera == set(range(1000 - (campo == 'unico'), 1032)), f'un segundo sin «{campo}» quita sus 32 ventanas' + (' y la fila anterior, que se queda sin segundo siguiente' if campo == 'unico' else ''))
    for v, que in ((0., 'cambio nulo'), (np.nan, 'etiqueta vacía')):
        b = base(); b['d1'][1000] = v; g, _ = G.filas_elegibles(**b); bien(set(range(31, G.SEG_DIA - 1)) - set(g.tolist()) == {1000}, f'{que}: solo sale esa fila')
    b = base(); b['valido1'][1000] = False; bien(1000 not in G.filas_elegibles(**b)[0], 'etiqueta no válida: sale')
    # filas contra una versión escrita de forma directa
    b = {k: rng.random(G.SEG_DIA) > .004 for k in ('unico', 'ok', 'finito', 'valido1')} | {'d1': rng.choice([-1., 0., 1., np.nan], G.SEG_DIA)}; g, m = G.filas_elegibles(**b); us = b['unico'] & b['ok'] & b['finito']
    ing = [i for i in range(31, G.SEG_DIA - 1) if us[i - 31:i + 1].all() and b['unico'][i + 1] and b['valido1'][i] and np.isfinite(b['d1'][i]) and b['d1'][i] != 0]
    bien(g.tolist() == ing and m['filas'] == len(ing) and m['segundos'] - sum(v for k, v in m.items() if k.startswith('sin_')) == len(ing), f'filas iguales a la versión directa ({len(ing)}) y los conteos cuadran')

    from sklearn.metrics import roc_auc_score
    nd, n = 20, 6000; y, dia = rng.integers(0, 2, n), np.sort(rng.integers(0, nd, n)); p = np.round(rng.normal(size=n) + .6*y, 1); q = np.round(rng.normal(size=n) + .5*y, 1); W = G.pesos_circulares()
    a, r = G.medir(y, p, dia, W); b, s = G.medir(y, q, dia, W); bien(abs(a - roc_auc_score(y, p)) < 1e-12, 'AUC con empates igual al de scikit-learn')
    bien(W.shape == (10_000, 20) and (W.sum(1) == 20).all(), '10 000 réplicas de 20 días')
    az = np.random.default_rng(G.SEMILLA_REMUESTREO); peor = 0
    for k in range(40):
        ini = az.integers(0, 20, 10); dias = [d for i in ini for d in (i, (i + 1) % 20)]; idx = np.concatenate([np.flatnonzero(dia == d) for d in dias]); peor = max(peor, abs(roc_auc_score(y[idx], p[idx]) - r[k]), abs(roc_auc_score(y[idx], q[idx]) - s[k]))
    bien(peor < 1e-12, f'40 réplicas iguales a repetir las filas a mano y con los mismos sorteos para las dos redes ({peor:.0e})')
    d = G.diferencia([(a, r)]*5, [(b, s)]*5, 97.5); bien(np.allclose(d['intervalo'], np.percentile(r - s, [1.25, 98.75])) and abs(d['media'] - (a - b)) < 1e-15, 'percentiles 1,25 y 98,75 de la diferencia pareada')
    y1 = np.ones(40, int); y1[:2] = 0; _, r1 = G.medir(y1, rng.random(40), np.repeat(np.arange(20), 2), W); ic, fuera = G.intervalo(r1, 95.); bien(0 < fuera < 10_000 and fuera == int((W[:, 0] == 0).sum()), f'réplicas de una sola clase: se descartan y se cuentan ({fuera})')
    bien(G.intervalo(np.full(9, np.nan), 95.) == (None, 9), 'sin réplicas útiles no hay intervalo')

    c = {k.rival: k for k in G.CONTRASTES}; t = G.cumple
    bien([(k.rival, k.papel, k.media_minima, k.semillas_a_favor) for k in G.CONTRASTES] == [('S', 'principal', .001, None), ('Sp', 'principal', .001, None), ('RG-Sp', 'secundario', .0005, 4), ('RG-S', 'secundario', .001, 4)], 'los cuatro contrastes del protocolo')
    bien(t(.001, 1e-9, None, c['S']) and not t(.000999999, 1e-9, None, c['S']) and not t(.01, 0., None, c['S']), 'igualar el margen cumple; límite inferior igual a cero, no')
    bien(t(.0005, 1e-9, 4, c['RG-Sp']) and not t(.0005, 1e-9, 3, c['RG-Sp']), 'los secundarios exigen 4 de 5 semillas')
    cte = lambda v: [(x, np.full(100, x)) for x in (v if isinstance(v, list) else [v]*5)]; M = {'RG': cte(.9), 'S': cte(.89), 'Sp': cte(.8995), 'RG-Sp': cte([.89, .89, .89, .9, .91]), 'RG-S': cte(.88)}
    K = {k.rival: G.contrastar(M, k) for k in G.CONTRASTES}; bien([K[x]['decision'] for x in ('S', 'Sp', 'RG-Sp', 'RG-S')] == [G.CUMPLE, G.NO_CUMPLE, G.NO_CUMPLE, G.CUMPLE] and K['RG-Sp']['a_favor'] == 3, 'decisiones con medidas inventadas; una diferencia de cero no cuenta a favor')
    x = G.conclusiones(K); bien(any('la base' in f and 'se cumple' in f for f in x) and any('No se puede afirmar que la atención aporte' in f for f in x) and not any(f.startswith('En 20 días nuevos') for f in x), 'ganar solo a uno no permite decir que gana a los dos')
    M2 = {k: v for k, v in M.items() if k != 'Sp'}; K = {k.rival: G.contrastar(M2, k) for k in G.CONTRASTES}; bien(K['Sp']['decision'] == G.SIN_DECISION and K['S']['decision'] == G.CUMPLE, 'si falta una red, su contraste queda sin decisión y los demás siguen')
    bien(all(k['decision'] == G.SIN_DECISION for k in (G.contrastar({n: v for n, v in M.items() if n != 'RG'}, k) for k in G.CONTRASTES)), 'si falta RG no hay ninguna decisión')
    todo = {k: cte(.89) for k in ('S', 'Sp', 'RG-Sp', 'RG-S')} | {'RG': cte(.9)}; x = G.conclusiones({k.rival: G.contrastar(todo, k) for k in G.CONTRASTES}); bien(x == ['En 20 días nuevos, RG superó a la base y al control de la tesis, entrenados con la misma información de mercado.', 'La atención aporta en RG: se cumplen los dos secundarios.'], 'frases del protocolo si se cumple todo')
    bien(not {'CS10', 'CTX', 'CS', 'A0', 'A1'} & set(R.CATALOGO) and not any(b in f for k in R.CORRIDAS for f in R.archivos(*k) for b in ('/todos/', 'ext_ctx', 'ext_cs', 'ext_r43', 'CS10')), 'no hay ninguna red de las otras pruebas ni CS10')


# ---------------------------------------------------------------- 2. lectura del archivo del grabador
def lectura():
    c, d = TMP + '/dias', '2023-11-24'; os.makedirs(c); t = time.time(); F.escribir_dia(c, d); print('   día escrito con el código del grabador en', round(time.time() - t), 's', flush=True)
    bien(P.estados(c, [d, '2023-11-20']) [d]['estado'] == 'correcto' and P.estados(c, ['2023-11-20'])['2023-11-20']['estado'] == 'ausente', 'archivo cerrado y con huella: correcto; el que no está, ausente')
    e = E.cargar_escalas(); D = E.leer_dia(E.archivo(c, d), d); X = E.construir(D, e); q = np.load(E.PREP + 'filas_fin.npz'); i = int(np.flatnonzero(q['nom'] == d)[0]); f = np.flatnonzero(q['dd'] == i); f = f[(q['kf'][f] - i*E.NK) % E.NK < 10*G.SEG_DIA]
    x21, fino = np.asarray(np.load(E.PREP + 'X21.npy', mmap_mode='r')[f]), np.asarray(np.load(E.PREP + 'fino2.npy', mmap_mode='r')[i*E.NK:(i + 1)*E.NK]); g, m = G.filas_elegibles(D['unico'], D['ok'], X['finito'], D['valido1'], D['d1'])
    u = np.unique((g[:, None] + E.ATRAS).ravel()); w = np.unique((10*u[:, None] + np.arange(-9, 1)).ravel())
    bien(len(f) == G.SEG_DIA and np.array_equal(X['x21'][u], x21[u]), f'21 canales idénticos a los del entrenamiento en los {len(u)} segundos que se usan'); bien(np.array_equal(X['fino'][w], fino[w]), f'14 canales de 100 ms idénticos en {len(w)} tramos')
    bien(np.array_equal(q['Y'][f[g]] > 0, D['d1'][g] > 0) and np.isin(f[g], q['ft']).all(), f'las {len(g)} filas y sus etiquetas están en el entrenamiento original'); print('   conteos', m)
    bien(P.pe60_como_al_entrenar() and abs(np.nanmean(D['rasgos'][:, 0])) < 2, 'pe60 sale igual que al entrenar'); L = {r[1] for r in sqlite3.connect(E.archivo(c, d)).execute('SELECT 1, pe60 FROM vivo_fut_rasgos_1s LIMIT 50')}; bien(L == {.123}, 'el archivo llevaba un pe60 falso y no se usó')
    V = (E.entrada_rg(X, g[:50]), E.entrada_tesis(X, g[:50])); bien(V[0][0].shape == (50, 32, 21) and V[0][1].shape == (50, 32, 14) and V[1].shape == (50, 32, 161) and all(v.dtype == np.float32 for v in (*V[0], V[1])), 'formas de entrada: 32 × 21, 32 × 14 y 32 × 161')
    bien(np.array_equal(V[1][:, -4:, 21:].reshape(50, 40, 14)[:, -32:], V[0][1]), 'los 32 tramos de RG son los últimos de los 320 que reciben S y Sp')

    # estropear una copia: cada fallo tiene que quitar sus filas
    def roto(sql, que, esperado):
        z = TMP + '/roto'; shutil.rmtree(z, ignore_errors=True); os.makedirs(z); shutil.copy(E.archivo(c, d), z); k = sqlite3.connect(E.archivo(z, d)); [k.execute(*s) for s in sql]; k.commit(); k.close(); D2 = E.leer_dia(E.archivo(z, d), d); X2 = E.construir(D2, e)
        g2, _ = G.filas_elegibles(D2['unico'], D2['ok'], X2['finito'], D2['valido1'], D2['d1']); fuera = set(g.tolist()) - set(g2.tolist()); bien(set(g2.tolist()) <= set(g.tolist()) and set(esperado) & set(g.tolist()) <= fuera, f'{que}: salen {len(fuera)} filas'); return z
    s0, T = int(g[len(g)//2]), G.inicio_ms(d); s0 = int(g[np.argmin(abs(g - 40_000))]); ms = T + 1000*s0; r32 = range(s0, s0 + 32)
    roto([('DELETE FROM tramos_100ms WHERE t_ms = ?', (ms,))], 'segundo sin tramos', r32); roto([('UPDATE tramos_100ms SET ok = 0 WHERE t_ms = ?', (ms,))], 'segundo con ok = 0', r32)
    roto([('DELETE FROM vivo_fut_rasgos_1s WHERE t_ms = ?', (ms,))], 'segundo sin rasgos', range(s0 - 1, s0 + 32)); roto([('UPDATE vivo_fut_rasgos_1s SET d1 = NULL WHERE t_ms = ?', (ms,))], 'etiqueta vacía', [s0])
    roto([('UPDATE vivo_fut_rasgos_1s SET valido1 = 0 WHERE t_ms = ?', (ms,))], 'etiqueta no válida', [s0]); roto([('UPDATE vivo_fut_rasgos_1s SET obi = NULL WHERE t_ms = ?', (ms,))], 'rasgo vacío', r32)
    k = sqlite3.connect(E.archivo(c, d)); Z = E.desempaquetar(k.execute('SELECT datos FROM tramos_100ms WHERE t_ms = ?', (ms,)).fetchone()[0]).copy(); k.close(); Z[3, 9] = np.nan; import zlib
    z = roto([('UPDATE tramos_100ms SET datos = ? WHERE t_ms = ?', (zlib.compress(Z.astype('<f4').tobytes(order='F'), 6), ms))], 'un tramo de 100 ms con un vacío', r32); shutil.copy(c + '/SHA256_dias.txt', z)
    bien(P.estados(z, [d])[d]['estado'] == 'huella distinta', 'archivo cambiado: huella distinta'); open(E.archivo(c, d) + '-wal', 'w').close(); bien(P.estados(c, [d])[d]['estado'].startswith('abierto'), 'archivo sin cerrar: no vale'); os.remove(E.archivo(c, d) + '-wal')


# ---------------------------------------------------------------- 3. mismas predicciones que las ya guardadas en validación
def redes():
    """12/12/2023: primer día de la validación, ya puntuado. Es el camino completo: archivo del grabador → entradas → red → puntuación."""
    d, c = '2023-12-12', TMP + '/val'; F.ULTIMO_DESARROLLO = d; os.makedirs(c); F.escribir_dia(c, d); F.ULTIMO_DESARROLLO = '2023-12-10'; D = E.leer_dia(E.archivo(c, d), d); X = E.construir(D, E.cargar_escalas()); q = np.load(E.PREP + 'filas_fin.npz'); i = int(np.flatnonzero(q['nom'] == d)[0])
    z = np.load(R.MICRO + '/EVALUACION_FINAL_pred.npz'); f = z['f']; m = np.flatnonzero(q['dd'][f] == i); g = (q['kf'][f[m]] - i*E.NK)//10; el, _ = G.filas_elegibles(D['unico'], D['ok'], X['finito'], D['valido1'], D['d1']); bien(np.isin(g, el).all() and len(g) > 1000, f'las {len(g)} filas de validación de ese día son elegibles')
    sig = lambda v: 1/(1 + np.exp(-v))
    for n, k in (('RG', 'red'), ('RG-R', 'gemela'), ('GRU2eg', 'gru')):
        for s in (101, 102, 103):
            a = R.predecir(R.cargar(n, s), n, X, g); b = z[f'{k}_s{s}'][m].astype(np.float64); b = b if b.min() < 0 or b.max() > 1 else np.log(b/(1 - b)); dif = np.abs(a - b).max(); bien(dif < 1e-4, f'{n} {s}: mismas puntuaciones que las guardadas (diferencia máxima {dif:.1e})')
    for s in R.S_TESIS:
        a = sig(R.predecir(R.cargar('S', s), 'S', X, g)); b = np.load(f'{R.RG}/pred_tesis/ext_tesis100_S_s{s}.npy')[m].astype(np.float64); dif = np.abs(a - b).max(); bien(dif < 1e-5, f'S {s}: mismas probabilidades que las guardadas (diferencia máxima {dif:.1e})')
    X['tabla'] = E.tabla(X, D['rejilla'], g)
    import datos_micro as DM
    t = np.empty_like(X['tabla']); t[:, :21] = np.load(E.PREP + 'X21.npy', mmap_mode='r')[f[m]]; t[:, 21:] = np.nan_to_num(DM.resumenes(np.load(f'{DM.MIC}/{d}.npy'), g)[0]); bien(np.array_equal(t, X['tabla']), 'las 113 variables de los modelos sin red son idénticas')
    bien(np.array_equal(R.predecir(None, 'obi', X, g), D['rasgos'][g, [r for r in E.RASGOS if r != 'pe60'].index('obi')].astype(np.float64)), 'la regla es el desequilibrio del libro')


# ---------------------------------------------------------------- 4. apertura única (con el cálculo sustituido por uno inventado)
def apertura():
    P.SALIDA, P.PREVIA = TMP + '/resultado', (TMP + '/RESULTADO_04.json', TMP + '/SIN_04.json', TMP + '/DECL.md'); D = G.dias_posibles(); c = TMP + '/nuevos'; os.makedirs(c); L = []
    for d in D:
        with open(E.archivo(c, d), 'w') as f: f.write('inventado ' + d)
        L.append(f'{R.sha(E.archivo(c, d))}  btc_100ms_{d}.sqlite')
    open(c + '/SHA256_dias.txt', 'w').write('\n'.join(L)); info = {'huellas': 'h1', 'faltaban_al_sellar': []}; fallos = {}; P.verificar = lambda: ({('RG', 101): 'x'}, dict(fallos), dict(info)); veces = []
    def calculo(*a, **k): assert len(a) == 6 and not k, 'la apertura no puede recortar filas ni inventar etiquetas'; veces.append(1); return {'conclusiones': ['inventado'], 'cobertura': {}, 'dias': []}
    P.recorrer = calculo; P.ahora = lambda: dt.datetime(2027, 1, 15, 23, 59, tzinfo=dt.timezone.utc); niega(lambda: P.abrir(c), 'no se puede abrir antes', 'antes de la fecha se niega')
    P.ahora = lambda: dt.datetime(2027, 1, 16, 0, 1, tzinfo=dt.timezone.utc); niega(lambda: P.abrir(c), '04/12 no está resuelta', 'sin resolver la prueba del 04/12 se niega')
    open(P.PREVIA[0], 'w').write('{"otra": 1}'); niega(lambda: P.abrir(c), 'no contiene una resolución', 'un archivo del 04/12 sin veredicto no vale'); os.remove(P.PREVIA[0]); open(P.PREVIA[1], 'w').write('{"VEREDICTO": "SIN DECISIÓN"}')
    os.rename(E.archivo(c, D[4]), TMP + '/guardado'); niega(lambda: P.abrir(c), 'no se pueden usar', 'un archivo ausente y no declarado detiene la apertura'); niega(lambda: P.abrir(c, [D[5]]), 'no se pueden usar', 'declarar perdido el día equivocado tampoco vale')
    bien(not os.path.exists(P.SALIDA + '/APERTURA.json') and not veces, 'ninguna negativa gasta la apertura'); fallos['Sp'] = {'20265022': 'roto'}; niega(lambda: P.abrir(c, [D[4]]), 'corridas decisivas que fallan', 'una red decisiva rota hay que declararla')
    def cae(*a, **k): raise RuntimeError('corte de luz')
    P.recorrer = cae; niega(lambda: P.abrir(c, [D[4]], ['Sp 20265022']), 'corte de luz', 'caída a medio camino'); bien(os.path.exists(P.SALIDA + '/APERTURA.json') and not os.path.exists(P.SALIDA + '/RESULTADO.json'), 'tras la caída queda anotada la apertura y no hay resultado'); P.recorrer = calculo
    niega(lambda: P.abrir(c, [D[4], D[6]], ['Sp 20265022']), 'no se pueden usar', 'el reintento no puede declarar otros días'); t = open(E.archivo(c, D[9])).read(); open(E.archivo(c, D[9]), 'a').write('x'); niega(lambda: P.abrir(c), 'no se pueden usar', 'el reintento no acepta un archivo cambiado'); open(E.archivo(c, D[9]), 'w').write(t)
    info['huellas'] = 'h2'; niega(lambda: P.abrir(c), 'no son los del primer intento', 'el reintento no acepta otras huellas del programa'); info['huellas'] = 'h1'
    with contextlib.redirect_stdout(io.StringIO()): r = P.abrir(c)
    bien(len(veces) == 1 and P.leer(P.SALIDA + '/RESULTADO.json')['conclusiones'] == ['inventado'] and r['conclusiones'] == ['inventado'], 'el reintento con los mismos archivos termina'); niega(lambda: P.abrir(c), 'ya hay un resultado', 'segunda apertura: se niega')
    niega(lambda: P.crear(P.SALIDA + '/RESULTADO.json', {}), 'ya existe', 'el resultado no se puede sobrescribir')


def huellas():
    f = TMP + '/HUELLAS.txt'; A = H.ahora; H.ahora = lambda: dt.datetime(2026, 12, 25, tzinfo=dt.timezone.utc); niega(lambda: H.escribir((), f), 'la prueba ya empezó', 'las huellas no se pueden escribir desde el 25/12 00:00 UTC'); H.ahora = A
    if H.que_falta(): niega(lambda: H.escribir((), f), 'faltan', 'con redes sin terminar no se escriben huellas')


# ---------------------------------------------------------------- 5. selección de días con archivos inventados
def seleccion():
    D = G.dias_posibles(); cortos, vacios = {D[2]}, {D[7]}; leidos = []; guardo = (E.leer_tiempos, E.leer_dia, E.construir, E.tabla)
    def tiempos(f, d): n = 77_759 if d in cortos else G.SEG_DIA; v = np.arange(G.SEG_DIA) < n; return {'unico': v, 'ok': v, 'valido1': v}
    def dia_(f, d): leidos.append(d); return tiempos(f, d) | {'d1': np.where(np.arange(G.SEG_DIA) % 2, 1., -1.)*(d not in vacios), 'rejilla': None}
    E.leer_tiempos, E.leer_dia, E.construir, E.tabla = tiempos, dia_, lambda D_, e: {'finito': np.ones(G.SEG_DIA, bool), 'obi': np.zeros(3)}, lambda *a: np.zeros(3); ok = {d: {'estado': 'correcto'} for d in D}
    try:
        S = P.seleccionar('x', D, ok, TMP + '/s1'); bien(S['dias'] == [d for d in D if d not in cortos | vacios][:20] and len(S['dias']) == 20 and S['dias'][-1] == D[21], 'salta el día corto y el que no tiene filas; llega justo a 20 con el último día')
        S = P.seleccionar('x', D, ok | {D[0]: {'estado': 'ausente'}}, TMP + '/s2'); bien(len(S['dias']) == 19, 'con un archivo perdido más quedan 19 días'); cortos.clear(); vacios.clear(); leidos.clear(); S = P.seleccionar('x', D, ok, TMP + '/s3'); bien(S['dias'] == D[:20] and leidos == D[:20], 'si todos valen usa los 20 primeros y no lee los otros dos')
        vacios.update(D[:3]); r = P.recorrer('x', D, ok, {}, {}, TMP + '/s4'); bien(r['conclusiones'][0].startswith('SIN DECISIÓN: 19') and 'auc' not in r and 'contrastes' not in r, 'con 19 días: cobertura, sin decisión y ningún AUC')
    finally: E.leer_tiempos, E.leer_dia, E.construir, E.tabla = guardo


if __name__ == '__main__':
    t = time.time()
    try:
        reglas(); seleccion(); huellas(); lectura()
        if 'rapidas' not in sys.argv: redes()
        apertura(); print(f'\n{n_ok} PRUEBAS CORRECTAS en {time.time() - t:.0f} s')
    finally: shutil.rmtree(TMP, ignore_errors=True)
