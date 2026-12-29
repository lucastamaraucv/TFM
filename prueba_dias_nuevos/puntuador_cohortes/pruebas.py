"""Pruebas del puntuador con datos inventados y un día de desarrollo. No leen ninguna cohorte."""
import sys, os
sys.path[:0] = ['C:/tscmp/puntuador_cohortes', 'C:/tscmp/codigo/cloud']
import numpy as np
from sklearn.metrics import roc_auc_score
import reglas as G, puntuar as P

DIA = 20_000; t0 = DIA*G.MS_DIA; rng = np.random.default_rng(7); N = 0


def caso(nombre, ok):
    global N; N += 1; print('  bien ' if ok else '  MAL  ', nombre); assert ok, nombre


def datos(n=200, ini=0):
    t = t0 + 1000*np.arange(ini, ini + n, dtype=np.int64); return t, rng.normal(size=(n, 10)).astype(np.float32), np.ones(n), np.ones(n, bool)


def filas(t, X, d1, v, dias=(DIA,)): return set(((t[G.elegibles(t, X, d1, v, dias)[0]] - t0)//1000).tolist())


t, X, d1, v = datos(); caso('día seguido: de la fila 31 a la penúltima', filas(t, X, d1, v) == set(range(31, 199)))
m = np.ones(200, bool); m[100] = False; caso('hueco: se pierde la fila anterior y las 32 siguientes', filas(t[m], X[m], d1[m], v[m]) == set(range(31, 99)) | set(range(132, 199)))
i = np.r_[np.arange(101), 100, np.arange(101, 200)]; caso('segundo repetido: se descartan las ventanas que lo contienen', filas(t[i], X[i], d1[i], v[i]) == set(range(31, 99)) | set(range(132, 199)))
a = X.copy(); a[50, 9] = np.nan; caso('rasgo vacío: 32 ventanas menos', filas(t, a, d1, v) == set(range(31, 50)) | set(range(82, 199)))
a = X.copy(); a[50, 3] = np.inf; caso('rasgo infinito: igual que vacío', filas(t, a, d1, v) == set(range(31, 50)) | set(range(82, 199)))
b = d1.copy(); b[60] = 0; b[61] = np.nan; b[62] = -1; w = v.copy(); w[63] = False; caso('sin cambio, sin etiqueta o no válida: fuera', filas(t, X, b, w) == set(range(31, 199)) - {60, 61, 63})
f, y, inf = G.elegibles(t, X, b, w, [DIA]); q = inf[DIA]; caso('los motivos suman todas las filas', sum(q[k] for k in ('sin_32_seguidos', 'rasgo_no_finito', 'sin_segundo_siguiente', 'sin_etiqueta', 'sin_cambio', 'filas')) == 200 and q['bajadas'] == 1)
t, X, d1, v = datos(200, 86_300); caso('medianoche: ninguna ventana ni etiqueta cruza de día', filas(t, X, d1, v, (DIA, DIA + 1)) == set(range(86_331, 86_399)) | set(range(86_431, 86_499)))
caso('un día fuera de la cohorte no entra', filas(t, X, d1, v) == set(range(86_331, 86_399)))

t = t0 + 1000*np.arange(3*86_400, dtype=np.int64); v = np.ones(len(t), bool); m = np.ones(len(t), bool); m[86_400:86_400 + 8_640] = False; m[2*86_400:2*86_400 + 8_641] = False
c = G.cobertura(t[m], v[m]); caso('90 % exacto vale y un segundo menos no', G.dias_validos(c, DIA, 40, DIA + 3) == [DIA, DIA + 1])
caso('un día sin terminar no cuenta', G.dias_validos(c, DIA, 40, DIA + 1) == [DIA]); caso('sin etiqueta válida no hay día válido', G.dias_validos(G.cobertura(t, ~v), DIA, 40, DIA + 3) == [])
r = {DIA: (86_400, True), DIA + 1: (100, True), DIA + 2: (100, True)}; s = {DIA: (86_400, True), DIA + 1: (86_400, True), DIA + 2: (99, True)}
caso('cada día sale de una sola fuente, por prioridad', P.elegir_fuentes([('pg', r), ('resp', s)], DIA, DIA + 3) == {DIA: 'pg', DIA + 1: 'resp'})

y = rng.integers(0, 2, 6000).astype(float); p = np.round(rng.normal(size=6000) + .5*y, 1); d = rng.integers(0, 12, 6000); caso('AUC igual a la de scikit-learn, con empates', abs(G.auc(y, p) - roc_auc_score(y, p)) < 1e-12)
for nom, W in (('por días', G.pesos_dias(12, 30, 3)), ('circular', G.pesos_circular(12, 30, 3))):
    r = G.replicas(p, y, d, 12, W); e = [roc_auc_score(np.concatenate([y[d == k] for k in range(12) for _ in range(int(w[k]))]), np.concatenate([p[d == k] for k in range(12) for _ in range(int(w[k]))])) for w in W]
    caso(f'remuestreo {nom}: igual que repetir las filas', np.abs(r - e).max() < 1e-12 and (W.sum(1) == 12).all())
z = np.zeros(12); r = G.replicas(p, np.where(d == 0, 1., 0.), d, 12, np.eye(12)); caso('una sola clase: réplica descartada', np.isnan(r).all() and G.intervalo(np.r_[r, .5, .6], 95.)[1] == 12)
sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']; import comun_cs, evaluar_cs as V
rr = V.boot({'a': p}, y, d, 12, 2, 50, 99)['a']; caso('mismo remuestreo circular que el evaluador ya sellado', np.abs(rr - G.replicas(p, y, d, 12, G.pesos_circular(12, 50, 99))).max() < 1e-12)

import caos_vivo as CV
with np.load('C:/datos_tslif/seg_fase0/2023-12-10.npz') as z_: T, mid = z_['T'].astype(np.int64), z_['mid'].astype(np.float64)
k = np.isfinite(mid) & (G.dia_utc(T) == G.dia_utc(T[0])); caso('pe60 rehecha = la del entrenamiento', np.array_equal(G.rehacer_pe60(T[k], mid[k]), CV.pe_rapida(mid).astype(np.float32)[k], equal_nan=True))


# reglas de decisión con probabilidades fabricadas
def fabricar(difs, n=8000, nd=40):
    """Cinco semillas por red. difs[red] = fuerza de la señal."""
    y = rng.integers(0, 2, n).astype(float); dp = np.sort(rng.integers(0, nd, n)); base = rng.normal(size=n); s = 1/(1 + np.exp(-(base + .8*y)))
    return {r: [1/(1 + np.exp(-(base + (.8 + f)*y))) if f else s for _ in range(5)] for r, f in difs.items()}, y, dp, list(range(nd))


R = P.contrastes('04-12', *fabricar({'A0': 0, 'S': 0, 'Sp': 0})); caso('04-12: redes iguales → equivalentes', R['VEREDICTO'] == 'EQUIVALENTES')
R = P.contrastes('04-12', *fabricar({'A0': .5, 'S': 0, 'Sp': 0})); caso('04-12: gana la atención', R['VEREDICTO'] == 'FAVORECE A LA RED CON ATENCIÓN')
R = P.contrastes('04-12', *fabricar({'A0': 0, 'S': 0, 'Sp': .5})); caso('04-12: gana el control', R['VEREDICTO'] == 'FAVORECE A LA RED DE CONTROL')
q = {'A0': 0, 'LSTM': 0, 'GRU': 0}
R = P.contrastes('A1', *fabricar(q | {'A1': .5}), B=300); caso('A1: confirmada', R['VEREDICTO'] == 'CONFIRMADA')
R = P.contrastes('A1', *fabricar(q | {'A1': 0}), B=300); caso('A1: sin diferencia → no confirmada', R['VEREDICTO'] == 'NO CONFIRMADA')
R = P.contrastes('A1', *fabricar(q | {'A1': -.5}), B=300); caso('A1: perjuicio', R['VEREDICTO'] == 'PERJUICIO CONSISTENTE')
q |= {'A1': 0, 'CTX-R': 0, 'LSTM36-P': 0}
R = P.contrastes('CTX', *fabricar(q | {'CTX': .5}), B=300); caso('CTX: confirmada y con mejora por contenido', R['VEREDICTO'] == 'CONFIRMADA' and R['elegir_por_contenido_mejora'])
R = P.contrastes('CTX', *fabricar(q | {'CTX': .5, 'CTX-R': .5}), B=300); caso('CTX: confirmada sin mejora por contenido', R['VEREDICTO'] == 'CONFIRMADA' and not R['elegir_por_contenido_mejora'])
R = P.contrastes('CTX', *fabricar(q | {'CTX': .5, 'CTX-R': 1.}), B=300); caso('CTX: inferior a pesos fijos → no confirmada', R['VEREDICTO'] == 'NO CONFIRMADA')
q |= {'CTX': 0}
R = P.contrastes('CS', *fabricar(q | {'CS': .5, 'CS-R': .5, 'CS-B': 0}), B=300); caso('CS: confirmada', R['VEREDICTO'] == 'CONFIRMADA')
R = P.contrastes('CS', *fabricar(q | {'CS': .5, 'CS-R': .5, 'CS-B': .5}), B=300); caso('CS: igual que promediar → no confirmada', R['VEREDICTO'] == 'NO CONFIRMADA')

caso('CS sin TS-LIF-CTX: los contrastes siguen y la prioridad queda sin decisión', (lambda r: r['VEREDICTO'] == 'CONFIRMADA' and r['perdida CTX - CS'] is None)(P.contrastes('CS', *fabricar({'CS': .5, 'CS-R': .5, 'CS-B': 0, 'A1': 0, 'A0': 0}), B=100)))
caso('prioridad: la tabla sellada, con 0,0015 incluido', [P.prioridad(*x)[:12] for x in ((True, True, .0015), (True, True, .00151), (False, True, None), (True, False, 0.), (True, True, None), (False, False, None))] == ['CS', 'CTX', 'CS', 'CTX', 'sin decisión', 'decisión vig'])

# apertura: reloj, base de datos, carpetas, sellos y redes SIMULADOS. Nunca se toca lo real.
import tempfile, json, datetime as dt, sqlite3
TMP = tempfile.mkdtemp().replace('\\', '/'); real = {k: getattr(P, k) for k in ('SAL', 'DEC', 'SUMAS', 'ahora', 'leer_pg', 'conectar', 'verificar', 'puntuar')}; P.log = lambda *a: None
G.MIN_SEGUNDOS = 90; pedidas = []; faltan = set(); roto = {'copia': False, 'puntuar': False}


def dia_falso(k, n=100, extra=0.):
    g = np.random.default_rng(k); d = {'t_ms': k*G.MS_DIA + 1000*np.arange(n, dtype=np.int64), 'valido1': np.ones(n, bool), 'mid': 9e4 + g.normal(size=100)[:n].cumsum() + extra, 'd1': g.normal(size=100)[:n]}
    return d | {r: g.normal(size=100)[:n] for r in G.RASGOS}


def pg_falso(cols, dias):
    pedidas.append((tuple(cols), len(list(dias))))
    if roto['copia'] and len(cols) > 2: raise ConnectionError('corte simulado')
    return P.juntar([{c: x[c] for c in cols} for k in dias for x in [dia_falso(k, 50 if k in faltan else 100)]], cols)


def puntuar_falso(c, D, dias, d, H, *a, **k):
    if roto['puntuar']: raise RuntimeError('corte simulado')
    return {'VEREDICTO': 'CONFIRMADA', 'perdida CTX - CS': .001, 'dias': dias, 'suma': float(D['mid'].sum()), 'pe': float(np.nansum(D['X'][:, G.I_PE]))} | k['extra']


def prohibido(*a): raise AssertionError('las pruebas no pueden conectarse a la base real')


REALES = [os.path.exists(P.SAL + c) for c in P.COH]


def montar(nombre, fecha, **dec):
    """Carpeta nueva con su decisión y su sello simulados."""
    d = f'{TMP}/{nombre}'; os.makedirs(d); P.SAL, P.DEC, P.SUMAS = f'{d}/cohorte_', f'{d}/DECISIONES.json', f'{d}/SUMAS.txt'; doc = f'{d}/doc.md'; open(doc, 'w').write('x'); faltan.clear(); pedidas.clear()
    json.dump({'autor': 'si', 'fecha': 'x', 'documento': doc, 'pe60': 'mid', 'respaldos': [], 'respaldo_en': [], 'a1_sin_resolver_no_bloquea': False} | dec, open(P.DEC, 'w')); sellar(); reloj(fecha)


def sellar(): open(P.SUMAS, 'w', encoding='utf-8').write(''.join(f'{h}  {f}\n' for f, h in (P.codigo() | {'DECISIONES.json': P.sha(P.DEC), json.load(open(P.DEC))['documento']: P.sha(json.load(open(P.DEC))['documento'])}).items()))
def reloj(f): P.ahora = lambda: dt.datetime.fromisoformat(f + 'T00:00:00+00:00')
def previa(c, v='CONFIRMADA'): os.makedirs(P.SAL + c); json.dump({'VEREDICTO': v}, open(f'{P.SAL}{c}/RESULTADO.json', 'w'))
def niega(c, texto):
    try: P.abrir(c)
    except (AssertionError, RuntimeError, ConnectionError) as e: return texto in str(e)
    return False


P.leer_pg, P.conectar, P.verificar, P.puntuar = pg_falso, prohibido, lambda c, cargar=False: (0, {}, {}), puntuar_falso
for c, f in (('04-12', '2027-01-13'), ('A1', '2027-01-29'), ('CTX', '2027-01-31'), ('CS', '2027-02-01')):
    montar('antes_' + c, f); caso(f'{c}: se niega a abrir antes de su fecha y sin leer nada', niega(c, 'no se puede abrir antes') and not pedidas)
montar('sello', '2027-01-20'); open(P.DEC, 'a').write(' '); caso('decisión cambiada tras el sello: se niega sin leer nada', niega('04-12', 'no coincide con el sello') and not pedidas)
montar('noautor', '2027-01-20', autor='no'); caso('sin el sí del autor: se niega', niega('04-12', 'decisión no válida') and not pedidas)
montar('respaldo_a1', '2027-01-20', respaldo_en=['A1']); caso('respaldo fuera de CTX y CS: se niega', niega('04-12', 'decisión no válida'))
montar('orden', '2027-02-05'); caso('orden registrado: A1 no se abre antes que la del 04/12', niega('A1', 'antes van'))

montar('unica', '2027-01-14'); R = P.abrir('04-12'); caso('cuarenta días: se abre con los 40 primeros', R['VEREDICTO'] == 'CONFIRMADA' and R['dias'] == list(range(P.dia_n('2026-12-05'), P.dia_n('2027-01-14'))))
caso('antes de fijar los días solo se piden tiempos y validez', pedidas[0][0] == ('t_ms', 'valido1') and pedidas[1] == (P.COLS, 40)); caso('segunda apertura: se niega', niega('04-12', 'apertura es única'))
montar('espera', '2027-01-14'); faltan.add(P.dia_n('2026-12-10')); caso('39 días antes del límite: espera, sin copiar datos ni dejar resultado', P.abrir('04-12') is None and not os.path.exists(P.SAL + '04-12/APERTURA.json') and len(pedidas) == 1)
reloj('2027-01-15'); R = P.abrir('04-12'); caso('al día siguiente se completa y salta el día no válido', len(R['dias']) == 40 and P.dia_n('2026-12-10') not in R['dias'])
montar('limite', '2027-01-16'); faltan.update(P.dia_n(f'2026-12-{x}') for x in (10, 11, 12)); a = P.abrir('04-12') is None and not os.path.exists(P.SAL + '04-12/SIN_APERTURA.json'); caso('límite sin 40 días: avisa y no cierra nada por su cuenta', a); P.abrir('04-12', True); caso('límite sin 40 días y orden de cerrar: sin decisión, y no se vuelve a intentar', os.path.exists(P.SAL + '04-12/SIN_APERTURA.json') and all(c == ('t_ms', 'valido1') for c, _ in pedidas) and niega('04-12', 'apertura es única'))

montar('corte1', '2027-01-14'); roto['copia'] = True; a = niega('04-12', 'corte simulado'); roto['copia'] = False; roto['puntuar'] = True; b = niega('04-12', 'corte simulado'); n = len(pedidas); roto['puntuar'] = False; bien = P.leer_pg; P.leer_pg = prohibido; R = P.abrir('04-12'); P.leer_pg = bien
caso('tras un corte se reanuda desde la copia, sin volver a leer la base', a and b and len(pedidas) == n and R['VEREDICTO'] == 'CONFIRMADA')
montar('corte2', '2027-01-14'); roto['puntuar'] = True; niega('04-12', 'corte'); roto['puntuar'] = False; open(P.SAL + '04-12/datos.npz', 'ab').write(b'x'); caso('copia alterada: se niega', niega('04-12', 'la copia de los datos cambió'))
montar('corte3', '2027-01-14'); roto['puntuar'] = True; niega('04-12', 'corte'); roto['puntuar'] = False; D = json.load(open(P.DEC)); D['pe60'] = 'grabada'; json.dump(D, open(P.DEC, 'w')); sellar(); caso('decisión cambiada después de abrir: se niega aunque se vuelva a sellar', niega('04-12', 'cambiaron después de abrir'))
montar('correccion', '2027-01-14'); roto['puntuar'] = True; niega('04-12', 'corte'); roto['puntuar'] = False; cod = P.codigo; viejo = cod(); P.codigo = lambda: viejo | {'reglas.py': '0'*64}; sellar(); caso('código cambiado después de abrir y sin explicar: se niega', niega('04-12', 'no hay CORRECCION_TECNICA.json'))
json.dump({'codigo_anterior': viejo, 'codigo_nuevo': P.codigo(), 'motivo': 'prueba'}, open(P.SAL + '04-12/CORRECCION_TECNICA.json', 'w')); R = P.abrir('04-12'); caso('con la corrección técnica documentada termina y la deja escrita', R['apertura']['correccion_tecnica']['motivo'] == 'prueba'); P.codigo = cod
montar('asterisco', '2027-01-14'); t = open(P.SUMAS, encoding='utf-8').read(); open(P.SUMAS, 'w', encoding='utf-8').write(t.replace('  ', ' *')); caso('el sello vale también con el formato de sha256sum en Windows', P.abrir('04-12')['VEREDICTO'] == 'CONFIRMADA')
montar('irrecuperable', '2027-02-05', a1_sin_resolver_no_bloquea=True); previa('04-12'); previa('A1')
def niega_sd(c, m, texto):
    try: P.sin_decision(c, m)
    except AssertionError as e: return texto in str(e)
    return False
caso('con las redes bien no se puede cerrar «sin decisión»', niega_sd('CTX', 'x', 'están bien')); verif = P.verificar
def rota(c, cargar=False): raise RuntimeError(f'{c}: falla una red decisoria')
P.verificar = rota; caso('red decisoria rota: abrir se niega', niega('CTX', 'red decisoria')); P.sin_decision('CTX', 'pesos perdidos'); caso('y se puede cerrar sin decisión, con su motivo', 'pesos perdidos' in json.load(open(P.SAL + 'CTX/SIN_APERTURA.json', encoding='utf-8'))['VEREDICTO'] and niega('CTX', 'apertura es única')); P.verificar = verif
caso('después CS ya no queda bloqueada y su prioridad es CS', P.abrir('CS')['PRIORIDAD'] == 'CS'); reloj('2027-01-31'); caso('antes de la fecha no se puede cerrar', niega_sd('CTX', 'x', 'antes del'))


def respaldo(nombre, dias, extra=0.):
    f = f'{TMP}/{nombre}.sqlite'; q = sqlite3.connect(f); q.execute(f"CREATE TABLE vivo_fut_rasgos_1s (fuente TEXT, {', '.join(P.COLS)})")
    for k in dias: x = dia_falso(k, 100, extra); q.executemany(f"INSERT INTO vivo_fut_rasgos_1s VALUES ('vivo', {', '.join('?'*len(P.COLS))})", [tuple(float(x[c][i]) if c != 't_ms' else int(x[c][i]) for c in P.COLS) for i in range(100)])
    q.commit(); q.close(); return f


ini, fin = P.dia_n('2026-12-23'), P.dia_n('2027-02-05'); buena, mala = respaldo('buena', range(ini, fin)), respaldo('mala', range(ini, fin), 1.); huecos = {ini + 1, ini + 2, ini + 3, ini + 4, ini + 20}
montar('resp', '2027-02-05', respaldos=[['mala', mala], ['buena', buena]], respaldo_en=['CTX', 'CS']); previa('04-12'); previa('A1'); faltan.update(huecos); R = P.abrir('CTX'); F = R['apertura']['fuente_por_dia']; I = R['apertura']['comparacion_respaldos']
caso('respaldo que no coincide: excluido; el que coincide: admitido', not I['mala']['admitido'] and I['buena']['admitido'] and I['buena']['iguales'] == 1.)
caso('los días que faltan salen enteros del respaldo; el resto, de la laptop', len(F) == 40 and {P.dia_n(k) for k, v in F.items() if v == 'buena'} == {k for k in huecos if k < ini + 40} and set(F.values()) == {'postgresql', 'buena'})
ref = sum(float(dia_falso(P.dia_n(k))['mid'].sum()) for k in F); caso('la copia junta las dos fuentes sin perder ni repetir segundos', abs(R['suma'] - ref) < 1e-3 and R['dias'] == sorted(R['dias']))
montar('resp2', '2027-02-04', respaldos=[['buena', buena]], respaldo_en=['CTX']); previa('04-12'); previa('A1'); faltan.update(huecos); caso('antes del límite no se usa el respaldo', P.abrir('CTX') is None and all(c == ('t_ms', 'valido1') for c, _ in pedidas))
montar('a1', '2027-02-05'); previa('04-12'); caso('A1 sin resolver bloquea CTX si el autor no decide otra cosa', niega('CTX', "antes van ['A1']"))
montar('a1b', '2027-02-05', a1_sin_resolver_no_bloquea=True); previa('04-12'); caso('con esa decisión, CTX se abre en su límite', P.abrir('CTX')['VEREDICTO'] == 'CONFIRMADA'); caso('y TS-LIF-CTX-S aplica la prioridad', P.abrir('CS')['PRIORIDAD'] == 'CS')
montar('a1d', '2027-02-05', a1_sin_resolver_no_bloquea=True); previa('04-12'); os.makedirs(P.SAL + 'A1'); open(P.SAL + 'A1/APERTURA.json', 'w').write('{}'); caso('si A1 está abierta y a medias, CTX espera', niega('CTX', "antes van ['A1']"))
montar('ruta', '2027-02-05', respaldos=[['buena', TMP + '/no_existe.sqlite']], respaldo_en=['CTX']); previa('04-12'); previa('A1'); faltan.update(huecos); caso('ruta de respaldo mal escrita: se niega y no cierra nada', niega('CTX', 'no existe el respaldo') and not os.path.exists(P.SAL + 'CTX/SIN_APERTURA.json'))
montar('a1c', '2027-02-04', a1_sin_resolver_no_bloquea=True); previa('04-12'); caso('con esa decisión, antes del límite sigue bloqueada', niega('CTX', "antes van ['A1']"))
for k, x in real.items(): setattr(P, k, x)
import shutil; shutil.rmtree(TMP); caso('las carpetas reales de resultados siguen como estaban', [os.path.exists(P.SAL + c) for c in P.COH] == REALES)
print(f'{N} pruebas correctas')
