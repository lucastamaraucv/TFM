"""Puntuador único de las cuatro cohortes selladas (04/12, 20/12 A1, 22/12 TS-LIF-CTX y 22/12 TS-LIF-CTX-S).

  puntuar.py verificar               huellas de protocolos, código y pesos, y carga estricta de cada red. No toca datos.
  puntuar.py cobertura <cohorte>     cuenta días válidos leyendo solo t_ms y valido1.
  puntuar.py ensayo <cohorte> [filas_por_dia]   todo el recorrido con días de desarrollo de 2023-24. Nunca lee la cohorte.
  puntuar.py abrir <cohorte>         apertura única. Se niega fuera de fecha, sin 40 días o sin DECISIONES.json del autor.
  puntuar.py abrir <cohorte> cerrar  solo si en el límite no hay 40 días y ya se revisaron la base y los respaldos: cierra sin decisión.
  puntuar.py sin_decision <cohorte> "<motivo>"   cierra sin decisión cuando una red decisoria es irrecuperable. Se niega si las redes están bien.

Cohortes: 04-12, A1, CTX, CS. La contraseña de PostgreSQL se recibe solo por PGPASSWORD en el proceso."""
import sys, os, re, json, time, glob, hashlib, datetime as dt
if not __debug__: raise SystemExit('no se ejecuta con python -O: quitaría las comprobaciones')
from concurrent.futures import ProcessPoolExecutor
AQUI = 'C:/tscmp/puntuador_cohortes'; sys.path[:0] = [AQUI]
import numpy as np
import reglas as G

O = 'C:/tscmp/out/'; S5 = (20261022, 20262022, 20263022, 20264022, 20265022); ESC = O + 'todos/A_s20261022/escalado.npz'
SHA_ESC = 'af649cb9bfcab00b6b66b9d529423a13da6a6d090d7f7efcba9cca9cfc754bf0'
CARPETA = {'A0': 'todos/A', 'S': 'todos/S', 'Sp': 'todos/Sp', 'A1': 'ext_r43/A1', 'LSTM': 'todos_comparadores/LSTM', 'GRU': 'todos_comparadores/GRU', 'CTX': 'ext_ctx/CTX',
           'CTX-R': 'ext_ctx/CTX-R', 'LSTM36-P': 'ext_ctx/LSTM36-P', 'CS': 'ext_cs/CS', 'CS-R': 'ext_cs/CS-R', 'CS-B': 'ext_cs/CS-B'}
PD = 'C:/tscmp/repo_TS_LIF/protocolos/datos_nuevos/PROTOCOLO_COHORTE_NUEVA_04-12.md'
COH = {  # desde = primer día UTC de la cohorte; abre y limite = medianoche UTC
    '04-12': dict(prot=PD, sello=PD + '.sha256', desde='2026-12-05', abre='2027-01-14', limite='2027-01-16', redes=('A0', 'S', 'Sp'), previas=()),
    'A1': dict(prot='C:/tscmp/ext_cohorte_a1/PROTOCOLO_COHORTE_A1_20-12.md', sello='C:/tscmp/ext_cohorte_a1/SHA256_PROTOCOLO_COHORTE_A1.txt', desde='2026-12-21', abre='2027-01-30',
               limite='2027-02-20', redes=('A1', 'A0', 'LSTM', 'GRU'), previas=('04-12',)),
    'CTX': dict(prot='C:/tscmp/ext_cohorte_ctx/PROTOCOLO_COHORTE_CTX_22-12.md', sello='C:/tscmp/ext_cohorte_ctx/SHA256_PROTOCOLO_COHORTE_CTX.txt', desde='2026-12-23', abre='2027-02-01',
                limite='2027-02-05', redes=('CTX', 'CTX-R', 'A1', 'A0', 'LSTM', 'GRU', 'LSTM36-P'), previas=('04-12', 'A1')),
    'CS': dict(prot='C:/tscmp/ext_cohorte_cs/PROTOCOLO_COHORTE_CS_22-12.md', sello='C:/tscmp/ext_cohorte_cs/SHA256_PROTOCOLO_COHORTE_CS.txt', desde='2026-12-24', abre='2027-02-02',
               limite='2027-02-05', redes=('CS', 'CS-R', 'CS-B', 'CTX', 'A1', 'A0', 'CTX-R', 'LSTM', 'GRU', 'LSTM36-P'), previas=('04-12', 'A1', 'CTX'))}
N_DIAS = 40
DESCRIPTIVAS = {'04-12': (), 'A1': ('LSTM', 'GRU'), 'CTX': ('LSTM', 'GRU', 'LSTM36-P'), 'CS': ('CTX', 'CTX-R', 'LSTM', 'GRU', 'LSTM36-P')}   # CTX solo cuenta en CS para la prioridad. Su fallo se documenta y no invalida los contrastes
SAL, DEC, SUMAS = O + 'cohorte_', AQUI + '/DECISIONES.json', AQUI + '/SHA256SUMS.txt'
NUMPY = '2.2.6'                                                                        # los empates de pe60 dependen de la versión
# (a, b, media mínima, semillas mínimas, límite inferior que hay que superar)
CONTRASTES = {'A1': (95., 20270130, [('A1', 'A0', .0005, 4, 0.)]),
              'CTX': (100*(1 - .05/3), 20270201, [('CTX', 'A1', .001, 4, 0.), ('CTX', 'A0', .001, 4, 0.), ('CTX', 'CTX-R', None, None, -.0005)]),
              'CS': (98.75, 20270202, [('CS', 'A1', .001, 4, 0.), ('CS', 'A0', .001, 4, 0.), ('CS', 'CS-B', None, 4, 0.), ('CS', 'CS-R', None, None, -.0005)])}
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
dia_n = lambda s: (dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days
dia_s = lambda k: str(dt.date(1970, 1, 1) + dt.timedelta(days=int(k)))


def ahora(): return dt.datetime.now(dt.timezone.utc)


def guardar(f, r):
    with open(f + '.tmp', 'w', encoding='utf-8') as a: json.dump(r, a, indent=1, ensure_ascii=False)
    os.replace(f + '.tmp', f)


# --------------------------------------------------------------------------------------------- sellos y redes
def huellas(c):
    """{(red, semilla): SHA-256 de pesos.pt} leído de los protocolos sellados."""
    nom = {'La red con atención': 'A0', 'La red base': 'S', 'La red de control': 'Sp'}; R = {}
    def tabla(prot):
        for l in open(prot, encoding='utf-8'):
            p = [x.strip().strip('`') for x in l.strip().strip('|').split('|')]
            if not l.startswith('|') or len(p) < 3 or not re.fullmatch(r'\d{8}', p[1]): continue
            h = [x for x in p[2:] if re.fullmatch(r'[0-9a-f]{64}', x)]; n = re.sub(r'\s*\(.*', '', p[0]); n = nom.get(n, n)
            if h: yield n, int(p[1]), h[0], p[2]
    for prot in ([PD] if c == 'A1' else []) + [COH[c]['prot']]:
        for n, s, h, carp in tabla(prot):
            if n not in COH[c]['redes']: continue
            if not re.fullmatch(r'[0-9a-f]{64}', carp): assert re.split(r'[\\/]', carp)[-1] == CARPETA[n].split('/')[-1] + f'_s{s}', (c, n, s, carp)
            assert R.setdefault((n, s), h) == h, ('dos huellas distintas', n, s)
    assert set(R) == {(n, s) for n in COH[c]['redes'] for s in S5}, (c, 'faltan redes', {(n, s) for n in COH[c]['redes'] for s in S5} - set(R))
    return R


def verificar(c, cargar=False):
    """Protocolo, documentos y código con la huella sellada, y pesos idénticos con carga estricta. Devuelve (nº de documentos, huellas, descriptivas que fallan)."""
    assert np.__version__ == NUMPY, f'numpy {np.__version__}: hay que usar el entorno tialifms ({NUMPY})'
    k = COH[c]; assert sha(k['prot']) in open(k['sello'], encoding='utf-8').read(), f'{c}: el protocolo no coincide con su sello'
    doc = re.findall(r'(?m)^- `(C:[^`]+)`: ([0-9a-f]{64})', open(k['prot'], encoding='utf-8').read())
    mal = [f for f, h in doc if sha(f) != h]; assert not mal, f'{c}: código o documentos cambiados: {mal}'
    assert sha(ESC) == SHA_ESC, 'escalado distinto'; H, fallo = huellas(c), {}
    for (n, s), h in H.items():
        try:
            assert sha(f'{O}{CARPETA[n]}_s{s}/pesos.pt') == h, 'pesos distintos'
            if cargar: cargar_red(n, s, h)
        except Exception as e:
            if n not in DESCRIPTIVAS[c]: raise RuntimeError(f'{c}: falla una red decisoria, {n} {s}: {e}') from e
            fallo[n] = f'{s}: {type(e).__name__}: {e}'
    return len(doc), {q: h for q, h in H.items() if q[0] not in fallo}, fallo


def hacer(n):
    sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/ext_n1', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud']
    import comun_cs, brazos as BZ, comparadores as CP, variantes_r43 as V, entrenar_ctx as C, red_cs as N
    if n in ('A0', 'S', 'Sp'): return BZ.hacer_red({'A0': 'A'}.get(n, n), G.T)
    if n == 'A1': return V.hacer_red('A1')
    if n in ('LSTM', 'GRU'): return CP.hacer_comparador(n)
    if n in ('CTX', 'CTX-R', 'LSTM36-P'): return C.hacer(n, np.load('C:/tscmp/ext_ctx/cuantiles_ctx.npy'))
    return N.hacer(n, np.load('C:/tscmp/ext_cs/cuantiles_cs.npy'))


def cargar_red(n, s, h=None):
    import torch
    f = f'{O}{CARPETA[n]}_s{s}/pesos.pt'; assert h is None or sha(f) == h, ('pesos distintos', n, s)
    r = hacer(n); r.load_state_dict(torch.load(f, map_location='cpu'), strict=True); return r.eval()


def identidad(d):
    """Huella conjunta de filas, rasgos, escalado, código y decisiones: una predicción solo se reutiliza si nada cambió."""
    return hashlib.sha256('|'.join([sha(f'{d}/filas.npz'), sha(f'{d}/X.npy'), sha(ESC), *codigo().values(), sha(DEC) if os.path.exists(DEC) else '-']).encode()).hexdigest()


def predecir(a):
    """Un proceso por red: probabilidades de las filas y, si la red la tiene, la salida del presente (z0)."""
    n, s, h, d, hilos = a; f = f'{d}/p_{n}_s{s}.npz'; idf = identidad(d)
    if os.path.exists(f):
        with np.load(f) as z:
            if str(z['identidad']) == idf and str(z['pesos']) == h and np.isfinite(z['p']).all() and len(z['p']) == len(np.load(f'{d}/filas.npz')['f']): return n, s, 0.
    import torch
    torch.set_num_threads(hilos); r = cargar_red(n, s, h); X, fil = np.load(f'{d}/X.npy', mmap_mode='r'), np.load(f'{d}/filas.npz')['f']
    e = np.load(ESC); mu, sd = e['mu'], e['sd']; P, Z, t0 = [], [], time.time()
    with torch.inference_mode():
        for i in range(0, len(fil), 1024):
            w = np.asarray(X[fil[i:i + 1024][:, None] + np.arange(-G.T + 1, 1)], np.float32); v = (w - mu)/sd
            np.nan_to_num(v, copy=False, nan=0., posinf=10., neginf=-10.); np.clip(v, -10., 10., out=v); x = torch.from_numpy(v.astype(np.float32))
            P.append(torch.sigmoid(r(x)).numpy()); Z += [r.presente(x[:, -1])[1].numpy()] if n in ('CTX', 'CTX-R', 'LSTM36-P', 'CS', 'CS-R', 'CS-B') else []
    p = np.concatenate(P); assert np.isfinite(p).all() and len(p) == len(fil), (n, s)
    np.savez(f[:-4] + '.tmp.npz', p=p, z0=np.concatenate(Z) if Z else np.zeros(0), identidad=idf, pesos=h); os.replace(f[:-4] + '.tmp.npz', f); return n, s, time.time() - t0


# --------------------------------------------------------------------------------------------- datos
def conectar():
    import psycopg2
    assert os.environ.get('PGPASSWORD'), 'falta PGPASSWORD: la da el autor para este proceso'
    c = psycopg2.connect(host='127.0.0.1', user='root', dbname='btc_cloud', connect_timeout=10); c.set_session(readonly=True, autocommit=True); return c


def columnas(filas, cols):
    """Filas de la base → un vector por columna. NULL pasa a NaN y, en valido1, a falso."""
    M = np.array([[np.nan if v is None else float(v) for v in f] for f in filas], np.float64).reshape(-1, len(cols))
    return {k: M[:, i].astype(np.int64) if k == 't_ms' else M[:, i] == 1 if k == 'valido1' else M[:, i] for i, k in enumerate(cols)}


def juntar(L, cols): return {k: np.concatenate([x[k] for x in L]) if L else np.zeros(0, np.int64 if k == 't_ms' else bool if k == 'valido1' else np.float64) for k in cols}


def leer_pg(cols, dias):
    """Columnas pedidas de los días pedidos, filtradas en origen y día a día."""
    L = []
    with conectar() as c, c.cursor() as q:
        for k in dias:
            q.execute(f"SELECT {', '.join(cols)} FROM btc_cloud.vivo_fut_rasgos_1s WHERE fuente = 'vivo' AND t_ms >= %s AND t_ms < %s ORDER BY t_ms", (k*G.MS_DIA, (k + 1)*G.MS_DIA)); L.append(columnas(q.fetchall(), cols))
    return juntar(L, cols)


def leer_sqlite(ruta, cols, dias):
    """Lo mismo desde un respaldo de la otra PC (un archivo o un patrón con un archivo por día), en solo lectura."""
    import sqlite3
    L, fs = [], sorted(glob.glob(ruta)); assert fs, f'no existe el respaldo {ruta}: hay que copiarlo antes de abrir'
    for f in fs:
        c = sqlite3.connect('file:' + f.replace('\\', '/').replace('#', '%23') + '?mode=ro', uri=True)
        for k in dias: L.append(columnas(c.execute(f"SELECT {', '.join(cols)} FROM vivo_fut_rasgos_1s WHERE fuente = 'vivo' AND t_ms >= ? AND t_ms < ? ORDER BY t_ms", (k*G.MS_DIA, (k + 1)*G.MS_DIA)).fetchall(), cols))
        c.close()
    M = juntar(L, cols); o = np.argsort(M['t_ms'], kind='stable'); return {k: v[o] for k, v in M.items()}


def huella_respaldo(ruta): return {os.path.basename(f): sha(f) for f in sorted(glob.glob(ruta))}


COLS = ('t_ms', 'mid') + G.RASGOS + ('d1', 'valido1')


def comparar_fuentes(P, R):
    """Parte de los segundos con etiqueta válida en ambas fuentes que coinciden en mid, nueve rasgos y d1 (≤ 1e-6)."""
    _, i, j = np.intersect1d(P['t_ms'], R['t_ms'], return_indices=True); v = P['valido1'][i] & R['valido1'][j]; ok = np.ones(int(v.sum()), bool)
    for k in ('mid',) + G.RASGOS[:9] + ('d1',):
        a, b = P[k][i][v], R[k][j][v]; ok &= (np.abs(a - b) <= 1e-6) | (np.isnan(a) & np.isnan(b))
    return int(v.sum()), float(ok.mean()) if v.any() else 0.


def elegir_fuentes(cobs, desde, hasta, n=N_DIAS):
    """Cada día entero sale de una sola fuente, por prioridad. cobs = [(nombre, cobertura), …]. Devuelve los n primeros días."""
    R = {}
    for k in range(desde, hasta):
        for nom, c in cobs:
            if G.dias_validos(c, k, 1, k + 1): R[k] = nom; break
        if len(R) == n: break
    return R


def datos_ensayo(ndias=28):
    """Días de validación de desarrollo (12/12/2023 a 13/01/2024) con la forma de la tabla en vivo. Nunca la prueba congelada."""
    L = sorted(f for c in ('seg_fase0', 'seg_impares') for f in glob.glob(f'C:/datos_tslif/{c}/*.npz') if '2023-12-12' <= os.path.basename(f)[:10] <= '2024-01-13')
    L = sorted(L, key=os.path.basename)[-ndias:]; P = {k: [] for k in ('t', 'mid', 'X', 'd1', 'valido1')}
    for f in L:
        with np.load(f) as z:
            t = z['T'].astype(np.int64); m = np.isfinite(z['mid']) & (G.dia_utc(t) == dia_n(os.path.basename(f)[:10]))     # el grabador solo guarda segundos con libro
            P['t'].append(t[m]); P['mid'].append(z['mid'][m].astype(np.float64)); P['X'].append(z['X'][m].astype(np.float32)); P['d1'].append(z['d1'][m].astype(np.float64)); P['valido1'].append(z['valido1'][m].astype(bool))
    D = {k: np.concatenate(v) for k, v in P.items()}; D['pe_grabada'] = G.CV.pe_rapida(D['X'][:, 0], 4, 60).astype(np.float32); return D, [dia_n(os.path.basename(f)[:10]) for f in L]


# --------------------------------------------------------------------------------------------- contrastes
def contrastes(c, P, y, dp, dias, B=10_000):
    """Aplica la regla sellada de cada protocolo. P[red] = lista de cinco vectores de probabilidades."""
    nd = len(dias); med = {n: [G.auc(y, p) for p in v] for n, v in P.items()}; ens = {n: np.mean([p.astype(np.float64) for p in v], 0) for n, v in P.items()}
    R = {'auc_por_semilla': med, 'auc_media': {n: float(np.mean(v)) for n, v in med.items()}, 'auc_ensamble': {n: G.auc(y, v) for n, v in ens.items()}}
    if c == '04-12':
        W = G.pesos_dias(nd, 2000, 20261029); r = {n: G.replicas(v, y, dp, nd, W) for n, v in ens.items()}
        def par(b): i, de = G.intervalo(r['A0'] - r[b], 95.); return {'dif': R['auc_ensamble']['A0'] - R['auc_ensamble'][b], 'ic95': i, 'replicas_descartadas': de}
        R['principal A - Sp'], R['A - S'] = par('Sp'), par('S'); lo, hi = R['principal A - Sp']['ic95']
        R['VEREDICTO'] = 'EQUIVALENTES' if -.001 < lo and hi < .001 else 'FAVORECE A LA RED CON ATENCIÓN' if lo > .001 else 'FAVORECE A LA RED DE CONTROL' if hi < -.001 else 'NO CONCLUYENTE'
        return R
    conf, sem, L = CONTRASTES[c]; W = G.pesos_circular(nd, B, sem); r = {n: [G.replicas(p, y, dp, nd, W) for p in v] for n, v in P.items()}; R['contrastes'], cumple = {}, []
    def par(a, b):
        d = [i - j for i, j in zip(med[a], med[b])]; i, de = G.intervalo(np.mean([x - z for x, z in zip(r[a], r[b])], 0), conf)
        return {'media': float(np.mean(d)), 'por_semilla': d, 'favorables': int(sum(x > 0 for x in d)), 'desfavorables': int(sum(x < 0 for x in d)), 'confianza': round(conf, 4), 'ic': i, 'replicas_descartadas': de}
    for a, b, mm, sm, li in L:
        q = par(a, b); q['condiciones'] = {'media': mm is None or q['media'] >= mm, 'semillas': sm is None or q['favorables'] >= sm, 'limite_inferior': q['ic'][0] > li}; q['cumple'] = all(q['condiciones'].values()); cumple.append(q['cumple']); R['contrastes'][f'{a} - {b}'] = q
    R['VEREDICTO'] = 'CONFIRMADA' if all(cumple) else 'NO CONFIRMADA'
    if c == 'A1':
        q = R['contrastes']['A1 - A0']
        if q['media'] < 0 and q['ic'][1] < 0 and q['desfavorables'] >= 4: R['VEREDICTO'] = 'PERJUICIO CONSISTENTE'
    if c == 'CTX':
        q = R['contrastes']['CTX - CTX-R']; R['elegir_por_contenido_mejora'] = bool(q['media'] >= .0005 and q['favorables'] >= 4 and q['ic'][0] > 0)
    if c == 'CS':
        q = R['contrastes']['CS - CS-R']; R['elegir_por_contenido_mejora'] = bool(q['ic'][0] > 0 and q['favorables'] >= 4); R['mejora_de_al_menos_0,0005'] = bool(q['ic'][0] >= .0005 and q['favorables'] >= 4)
        R['perdida CTX - CS'] = float(np.mean([i - j for i, j in zip(med['CTX'], med['CS'])])) if 'CTX' in med else None
    pr = COH[c]['redes'][0]; R['descriptivos'] = {f'{n} - {pr}': par(n, pr) for n in COH[c]['redes'][1:] if n in P and f'{pr} - {n}' not in R['contrastes']}   # como los nombran los protocolos: rival menos candidata
    e = 1e-7; R['bce'] = {n: float(np.mean([-(y*np.log(np.clip(p, e, 1 - e)) + (1 - y)*np.log(np.clip(1 - p.astype(np.float64), e, 1))).mean() for p in v])) for n, v in P.items()}
    return R


def prioridad(ctx, cs, perdida):
    """Tabla de prioridad sellada el 22/12. perdida = media de CTX - CS en las filas de la cohorte de CS."""
    if ctx and cs: return 'sin decisión: falta la diferencia CTX - CS' if perdida is None else 'CS' if perdida <= .0015 else 'CTX'
    return 'CS' if cs else 'CTX' if ctx else 'decisión vigente sobre A1 y A0'


def grupos(c, P, y, dk, dias, t, mid):
    """Bloques de siete días y, en el protocolo del 04/12, terciles de volatilidad. Solo descriptivo."""
    ens = {n: np.mean([p.astype(np.float64) for p in v], 0) for n, v in P.items()}; ini = dia_n(COH[c]['desde']) if min(dias) >= dia_n(COH[c]['desde']) else min(dias)
    def res(ds):
        m = np.isin(dk, ds); u = int(y[m].sum()); b = int(m.sum() - u)
        return {'dias': [dia_s(k) for k in ds], 'filas': int(m.sum()), 'subidas': u, 'bajadas': b, } | ({'auc': (q := {n: G.auc(y[m], v[m]) for n, v in ens.items()})} | ({'A - S': q['A0'] - q['S'], 'A - Sp': q['A0'] - q['Sp']} if c == '04-12' else {}) if u and b else {'auc': 'una sola clase'})
    R = {'bloques_7_dias': {dia_s(ini + 7*j): res([k for k in dias if (k - ini)//7 == j]) for j in sorted({(k - ini)//7 for k in dias})}}
    if c == '04-12':
        vol = {k: G.volatilidad_dia(t, mid, k) for k in dias}; o = sorted(dias, key=lambda k: (vol[k], k))
        R['terciles_volatilidad'] = {nm: res(sorted(g)) | {'volatilidad': [vol[g[0]], vol[g[-1]]]} for nm, g in zip(('baja', 'media', 'alta'), [[int(k) for k in x] for x in np.array_split(o, 3)])}
    return R


# --------------------------------------------------------------------------------------------- recorrido
def puntuar(c, D, dias, d, H, procesos, hilos, por_dia=None, B=10_000, extra=None):
    """Filas → predicciones → contrastes. D: t, mid, X (diez rasgos sin escalar), d1 y valido1."""
    os.makedirs(d, exist_ok=True); f, y, inf = G.elegibles(D['t'], D['X'], D['d1'], D['valido1'], dias)
    if por_dia:
        g = np.random.default_rng(1); k = G.dia_utc(D['t'][f]); f = np.sort(np.concatenate([g.choice(f[k == j], min(por_dia, int((k == j).sum())), replace=False) for j in np.unique(k)]))
    con = [k for k in dias if inf[k]['filas']]; R = {'cohorte': c, 'dias': [dia_s(k) for k in dias], 'cobertura_por_dia': {dia_s(k): v for k, v in inf.items()}, 'dias_con_filas': len(con), 'filas': int(len(f))} | (extra or {})
    if por_dia is None and len(con) < N_DIAS: return R | {'VEREDICTO': f'SIN DECISIÓN: solo {len(con)} días con filas elegibles'}
    if not os.path.exists(f'{d}/filas.npz'): np.save(f'{d}/X.npy', D['X']); np.savez(f'{d}/filas.tmp.npz', f=f, t=D['t'][f], y=y[f]); os.replace(f'{d}/filas.tmp.npz', f'{d}/filas.npz')
    assert np.array_equal(np.load(f'{d}/X.npy', mmap_mode='r'), D['X'], equal_nan=True), 'los rasgos guardados no son estos'
    with np.load(f'{d}/filas.npz') as z: assert np.array_equal(z['f'], f) and np.array_equal(z['t'], D['t'][f]) and np.array_equal(z['y'], y[f]), 'las filas guardadas no son estas'
    R['sha256_filas'], R['sha256_rasgos'] = sha(f'{d}/filas.npz'), sha(f'{d}/X.npy'); log(c, len(f), 'filas,', len(con), 'días,', len(H), 'redes'); t0 = time.time()
    with ProcessPoolExecutor(procesos) as ex:
        F, mal = {q: ex.submit(predecir, (*q, h, d, hilos)) for q, h in H.items()}, {}
        for (n, s), q in F.items():
            try: log('  ', n, s, round(q.result()[2]), 's')
            except Exception as e:
                if n not in DESCRIPTIVAS[c]: raise                                       # una red decisoria detiene la prueba; se reanuda desde la copia
                mal[n] = f'{s}: {type(e).__name__}: {e}'
    if mal: R['redes_descriptivas_con_fallo'] = mal; H = {q: h for q, h in H.items() if q[0] not in mal}
    R['minutos_prediccion'] = round((time.time() - t0)/60, 1); P, Z = {}, {}
    for n in dict.fromkeys(q[0] for q in H):
        for s in S5:
            with np.load(f'{d}/p_{n}_s{s}.npz') as z: P.setdefault(n, []).append(z['p']); Z.setdefault(n, []).append(z['z0'])
    yy, dk = y[f], G.dia_utc(D['t'][f]); dp = np.searchsorted(con, dk); R |= contrastes(c, P, yy, dp, con, B) | grupos(c, P, yy, dk, con, D['t'], D['mid'])
    R['auc_salida_del_presente'] = {n: [G.auc(yy, v) for v in z] for n, z in Z.items() if len(z[0])}
    R['sha256_predicciones'] = {f'{n}_s{s}': sha(f'{d}/p_{n}_s{s}.npz') for (n, s) in H}; return R


DEPENDENCIAS = tuple('C:/tscmp/' + x for x in (                                        # todo el código propio que se carga al construir las doce redes
    'src/brazos.py', 'src/comparadores.py', 'ext_r43/variantes_r43.py', 'ext_ctx/red_ctx.py', 'ext_ctx/entrenar_ctx.py', 'ext_ctx/cuantiles_ctx.npy', 'ext_cs/red_cs.py', 'ext_cs/comun_cs.py', 'ext_cs/cuantiles_cs.npy', 'ext_n1/red_n1.py',
    *('codigo/cloud/' + y for y in ('tialif_2h.py', 'tiafix_atencion.py', 'tialif_2h_pruebas_atencion.py', 'tia1s_modelo.py', 'tialif_variantes.py', 'tslif_dh2.py', 'tslif_puro.py', 'tslif_v2.py', 'h1min_tia.py', 'recursos.py', 'rutas.py'))))


def codigo(): return {f: sha(f'{AQUI}/{f}') for f in ('reglas.py', 'puntuar.py')} | {'caos_vivo.py': sha('C:/tscmp/codigo/web_monitor/caos_vivo.py')} | {f: sha(f) for f in DEPENDENCIAS}


def codigo_sin_sellar():
    """Archivos propios cargados en este proceso que no están en la lista sellada."""
    F = {os.path.abspath(x).replace('\\', '/') for m in list(sys.modules.values()) if (x := getattr(m, '__file__', None))}
    return sorted(x for x in F if x.startswith('C:/tscmp/') and x not in DEPENDENCIAS and not x.startswith(AQUI + '/') and x != 'C:/tscmp/codigo/web_monitor/caos_vivo.py')


def decisiones(c):
    """Decisiones del autor, selladas junto con el código y el documento que las explica."""
    assert os.path.exists(SUMAS) and os.path.exists(DEC), 'el puntuador no está sellado o falta la decisión del autor'
    sel = {q[1].strip().lstrip('*'): q[0] for q in (l.split(None, 1) for l in open(SUMAS, encoding='utf-8')) if len(q) == 2}; D = json.load(open(DEC, encoding='utf-8'))
    for f, h in {**codigo(), 'DECISIONES.json': sha(DEC), D['documento']: sha(D['documento'])}.items(): assert sel.get(f) == h, f'no coincide con el sello: {f}'
    assert set(D) == {'autor', 'fecha', 'documento', 'pe60', 'respaldos', 'respaldo_en', 'a1_sin_resolver_no_bloquea'} and D['autor'] == 'si' and D['pe60'] in ('mid', 'grabada') and set(D['respaldo_en']) <= {'CTX', 'CS'} and isinstance(D['a1_sin_resolver_no_bloquea'], bool), 'decisión no válida'
    return D, (D['respaldos'] if c in D['respaldo_en'] else [])                       # respaldos = [[nombre, ruta], …] por orden de prioridad


def elegir_dias(c, resp, hoy):
    """Días y fuente de cada uno, mirando solo tiempos y validez. (None, …) si todavía hay que esperar."""
    k = COH[c]; a, lim = dia_n(k['desde']), dia_n(k['limite']); z = min(hoy, lim); r = range(a, z); v = leer_pg(('t_ms', 'valido1'), r); cobs = {'postgresql': G.cobertura(v['t_ms'], v['valido1'])}
    pg = G.dias_validos(cobs['postgresql'], a, N_DIAS, z); inf = {}
    if len(pg) == N_DIAS or hoy < lim or not resp: F = dict.fromkeys(pg, 'postgresql')
    else:
        for nom, ruta in resp:                                                          # cada respaldo se valida por separado y ANTES de elegir los días
            w = leer_sqlite(ruta, ('t_ms', 'valido1'), r); q = G.cobertura(w['t_ms'], w['valido1']); com = [i for i in r if G.dias_validos(cobs['postgresql'], i, 1, i + 1) and G.dias_validos(q, i, 1, i + 1)]
            n, igual = comparar_fuentes(leer_pg(COLS, com), leer_sqlite(ruta, COLS, com)) if com else (0, 0.); inf[nom] = {'dias_comunes': len(com), 'segundos': n, 'iguales': igual, 'admitido': bool(n and igual >= .999), 'archivos': huella_respaldo(ruta)}
            if inf[nom]['admitido']: cobs[nom] = q
        F = elegir_fuentes(list(cobs.items()), a, z)
    return (None if len(F) < N_DIAS and hoy < lim else F), {'validos_postgresql': len(pg), 'comparacion_respaldos': inf, 'segundos_por_dia': {n: {dia_s(i): x[0] for i, x in g.items()} for n, g in cobs.items()}}


def prio(c, R):
    """Con las dos candidaturas resueltas (CS es la última), aplica la tabla de prioridad."""
    if c != 'CS': return {}
    x = f'{SAL}CTX/RESULTADO.json'; ctx = os.path.exists(x) and json.load(open(x, encoding='utf-8')).get('VEREDICTO') == 'CONFIRMADA'
    return {'PRIORIDAD': prioridad(ctx, R.get('VEREDICTO') == 'CONFIRMADA', R.get('perdida CTX - CS'))}


def abrir(c, cerrar=False):
    """Apertura única. Estado en disco: APERTURA.json (días y fuentes) → datos.npz (copia inmutable) → RESULTADO.json. Un fallo se reanuda solo desde esa copia."""
    k = COH[c]; t = ahora(); hoy = (t.date() - dt.date(1970, 1, 1)).days; d = SAL + c; res, sin, ap, dat = (f'{d}/{x}' for x in ('RESULTADO.json', 'SIN_APERTURA.json', 'APERTURA.json', 'datos.npz'))
    assert not os.path.exists(res) and not os.path.exists(sin), 'esta cohorte ya se resolvió: la apertura es única'
    assert hoy >= dia_n(k['abre']), f"{c}: no se puede abrir antes del {k['abre']} 00:00 UTC"
    dec, resp = decisiones(c); falta = [p for p in k['previas'] if not any(os.path.exists(f'{SAL}{p}/{x}') for x in ('RESULTADO.json', 'SIN_APERTURA.json'))]
    if dec['a1_sin_resolver_no_bloquea'] and hoy >= dia_n(k['limite']) and hoy < dia_n(COH['A1']['limite']) and not os.path.exists(f'{SAL}A1/APERTURA.json'): falta = [p for p in falta if p != 'A1']   # el límite de A1 (20/02) es posterior al de CTX y CS (05/02)
    assert not falta, f'antes van {falta}: el orden está registrado'
    _, H, fallo = verificar(c, cargar=True); os.makedirs(d, exist_ok=True); base = {'codigo': codigo(), 'decisiones': sha(DEC), 'redes_descriptivas_no_disponibles': fallo}
    if not os.path.exists(ap):
        F, inf = elegir_dias(c, resp, hoy)
        if F is None: log(c, f"todavía no: {inf['validos_postgresql']} de {N_DIAS} días válidos"); return None
        if len(F) < N_DIAS and not cerrar:
            log(c, f'límite alcanzado con {len(F)} de {N_DIAS} días. NO se ha cerrado nada: revisa la base y los respaldos. Para cerrar sin decisión: puntuar.py abrir {c} cerrar', inf['comparacion_respaldos']); return None
        if len(F) < N_DIAS: guardar(sin, base | inf | {'resuelto_utc': t.isoformat(), 'VEREDICTO': f'SIN DECISIÓN: {len(F)} de {N_DIAS} días válidos'} | prio(c, {})); log(c, 'sin 40 días: no se abre'); return None
        guardar(ap + '.nuevo', base | inf | {'abierto_utc': t.isoformat(), 'fuente_por_dia': {dia_s(i): n for i, n in F.items()}}); os.rename(ap + '.nuevo', ap)   # en Windows falla si ya existe
    A = json.load(open(ap, encoding='utf-8')); assert A['decisiones'] == base['decisiones'], 'las decisiones cambiaron después de abrir'
    if A['codigo'] != base['codigo']:                                                    # solo la corrección técnica documentada que admiten los protocolos («Fallos técnicos»)
        x = f'{d}/CORRECCION_TECNICA.json'; K = json.load(open(x, encoding='utf-8')) if os.path.exists(x) else {}
        assert K.get('codigo_nuevo') == base['codigo'] and K.get('codigo_anterior') == A['codigo'] and K.get('motivo'), 'el código cambió después de abrir y no hay CORRECCION_TECNICA.json que lo explique'
        A['correccion_tecnica'] = K
    F = {dia_n(i): n for i, n in A['fuente_por_dia'].items()}
    if not os.path.exists(dat):
        for nom, ruta in resp: assert nom not in F.values() or A['comparacion_respaldos'][nom]['archivos'] == huella_respaldo(ruta), f'el respaldo {nom} cambió después de abrir'
        L = [leer_pg(COLS, [i for i in F if F[i] == 'postgresql'])] + [leer_sqlite(ruta, COLS, [i for i in F if F[i] == nom]) for nom, ruta in resp if nom in F.values()]
        M = juntar(L, COLS); o = np.argsort(M['t_ms'], kind='stable'); np.savez(dat[:-4] + '.tmp.npz', **{n: v[o] for n, v in M.items()}); open(dat + '.sha256', 'w').write(sha(dat[:-4] + '.tmp.npz')); os.replace(dat[:-4] + '.tmp.npz', dat)   # primero la huella: un corte entre ambos pasos solo obliga a repetir la copia
    assert open(dat + '.sha256').read() == sha(dat), 'la copia de los datos cambió'
    with np.load(dat) as z: M = {n: z[n] for n in COLS}
    D = {'t': M['t_ms'], 'mid': M['mid'], 'X': np.stack([M[n] for n in G.RASGOS], 1).astype(np.float32), 'd1': M['d1'], 'valido1': M['valido1']}
    if dec['pe60'] == 'mid': D['X'][:, G.I_PE] = G.rehacer_pe60(D['t'], D['mid'])
    R = puntuar(c, D, sorted(F), d, H, 3, 4, extra={'apertura': A, 'sha256_datos': sha(dat), 'pe60': dec['pe60']})
    R |= prio(c, R); guardar(res, R); log(c, R['VEREDICTO']); return R


def sin_decision(c, motivo):
    """Cierra sin decisión una prueba con una red decisoria irrecuperable. Se niega si las redes están bien o si ya se resolvió."""
    k = COH[c]; d = SAL + c; t = ahora(); assert motivo.strip(), 'falta el motivo'; assert (t.date() - dt.date(1970, 1, 1)).days >= dia_n(k['abre']), f"{c}: no se puede cerrar antes del {k['abre']} 00:00 UTC"
    assert not any(os.path.exists(f'{d}/{x}') for x in ('RESULTADO.json', 'SIN_APERTURA.json')), 'esta cohorte ya se resolvió: la apertura es única'; dec, _ = decisiones(c)
    falta = [p for p in k['previas'] if not any(os.path.exists(f'{SAL}{p}/{x}') for x in ('RESULTADO.json', 'SIN_APERTURA.json'))]; assert not falta, f'antes van {falta}: el orden está registrado'
    try: verificar(c, cargar=True)
    except RuntimeError as e: fallo = str(e)
    else: raise AssertionError('todas las redes decisorias están bien: no hay motivo para cerrar sin decisión')
    os.makedirs(d, exist_ok=True); guardar(f'{d}/SIN_APERTURA.json', {'resuelto_utc': t.isoformat(), 'codigo': codigo(), 'fallo': fallo, 'VEREDICTO': f'SIN DECISIÓN: fallo técnico: {motivo}'} | prio(c, {})); log(c, 'cerrada sin decisión')


def ensayo(c, por_dia=400):
    d = f'{O}ensayo_cohortes_v3/{c}'; _, H, _ = verificar(c); D, dias = datos_ensayo(); dif = float(np.nanmax(np.abs(D['pe_grabada'] - G.rehacer_pe60(D['t'], D['mid']))))
    D['X'] = np.hstack([D['X'], G.rehacer_pe60(D['t'], D['mid'])[:, None]]); R = puntuar(c, D, dias, d, H, 2, 2, por_dia=por_dia, extra={'ENSAYO': 'días de desarrollo; no es un resultado', 'dif_max_pe60_grabada_y_mid': dif})
    guardar(f'{d}/ENSAYO.json', R); log(c, 'ensayo terminado', R['minutos_prediccion'], 'min')


if __name__ == '__main__':
    m, c = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
    if m == 'verificar':
        for c in COH: n, H, f = verificar(c, cargar=True); log(c, 'correcto:', len(H), 'redes,', n, 'documentos con huella en su protocolo', f or '')
        x = codigo_sin_sellar(); assert not x, f'código cargado que no está en la lista: {x}'; log(len(codigo()), 'archivos de código con huella')
        if os.path.exists(SUMAS): D, _ = decisiones('CTX'); log('sello y decisiones correctos:', D['fecha'])
        else: log('todavía sin sellar')
    elif m == 'cobertura':
        r = range(dia_n(COH[c]['desde']), (ahora().date() - dt.date(1970, 1, 1)).days); v = leer_pg(('t_ms', 'valido1'), r); q = G.cobertura(v['t_ms'], v['valido1'])
        for k in r: log(dia_s(k), q.get(k, (0, False))[0], 'VÁLIDO' if G.dias_validos(q, k, 1, k + 1) else 'no válido')
        log('días válidos:', len(G.dias_validos(q, r.start, 999, r.stop)))
    elif m == 'ensayo': ensayo(c, int(sys.argv[3]) if len(sys.argv) > 3 else 400)
    elif m == 'abrir': abrir(c, sys.argv[3:] == ['cerrar'])
    elif m == 'sin_decision': sin_decision(c, sys.argv[3])
    else: raise SystemExit(__doc__)
