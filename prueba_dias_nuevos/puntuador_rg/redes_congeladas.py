"""Catálogo de lo que se puntúa en los días de RG, carga estricta y predicción. Solo está lo que nombra el apartado 4 del protocolo:
ninguna red de las otras cuatro pruebas ni CS10. Cada proceso usa un hilo, así el resultado no depende de cuántos procesos haya."""
import os
os.environ.update({v: '1' for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'HILOS')})
os.environ['NUMBA_CACHE_DIR'] = 'C:/tscmp/puntuador_rg/cache_numba'                       # para no escribir en ext_micro
import hashlib, json, sys
from collections import namedtuple
import numpy as np

RG, MICRO, TESIS = 'C:/tscmp/out/ext_rg_tesis', 'C:/tscmp/out/ext_micro', 'C:/tscmp/out/ext_tesis100'
S_RG, S_TESIS = (101, 102, 103, 104, 105), (20261022, 20262022, 20263022, 20264022, 20265022)
Red = namedtuple('Red', 'tipo parametros semillas decide')                               # parametros = variables de entrada en los modelos sin red
CATALOGO = {'RG': Red('rg', 57_819, S_RG, True), 'S': Red('tesis', 16_525, S_TESIS, True), 'Sp': Red('tesis', 20_733, S_TESIS, True),
            'RG-Sp': Red('rg', 57_803, S_RG, True), 'RG-S': Red('rg', 38_945, S_RG, True),
            'RG-R': Red('rg', 54_531, S_RG, False), 'RG-B': Red('rg', 52_051, S_RG, False), 'GRU2eg': Red('rg', 38_121, S_RG, False),
            'LSTM2eg': Red('rg', 39_803, S_RG, False), 'A': Red('tesis', 21_197, S_TESIS, False),
            'GBM4': Red('tabla', 113, (0,), False), 'GBM6': Red('tabla', 113, (0,), False), 'ET': Red('tabla', 113, (0,), False), 'LOG': Red('tabla', 113, (0,), False),
            'obi': Red('regla', 0, (0,), False)}
CORRIDAS = [(n, s) for n, r in CATALOGO.items() for s in r.semillas]
nombre = lambda n, s: f'{n} {s}' if s else n
LOTE = {'rg': 4096, 'tesis': 1024}


def sha(ruta):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def archivos(n, s):
    """[pesos, registro del entrenamiento, …] de una corrida. El primero es el que se carga."""
    t = CATALOGO[n].tipo
    if t == 'tesis': return [f'{TESIS}/{n}_s{s}/{f}' for f in ('pesos.pt', 'FIN.json', 'escalado.npz')]
    if t == 'tabla': return [f'{RG}/tab_{n}.joblib', f'{RG}/tab_{n}.json']
    if t == 'regla': return []
    d = MICRO if n in ('RG', 'RG-R', 'GRU2eg') and s <= 103 else RG; return [f'{d}/fin_{n}_s{s}.pt', f'{d}/fin_{n}_s{s}.json']


def problema(n, s):
    """None si el entrenamiento terminó y sus archivos cuadran con su registro; si no, qué pasa."""
    A, r = archivos(n, s), CATALOGO[n]; falta = [f for f in A if not os.path.exists(f)]
    if falta: return 'no existe ' + falta[0]
    if not A: return None
    j = json.load(open(A[1], encoding='utf-8'))
    if r.tipo == 'rg': bien = (j['red'], j['semilla'], j['epocas'], j['filas'], j['parametros'], j['sha_pesos']) == (n, s, 60, 'filas_fin.npz', r.parametros, sha(A[0]))
    elif r.tipo == 'tabla': bien = (j['modelo'], j['variables'], j['sha']) == (n, r.parametros, sha(A[0]))
    else:
        import entradas_rg as E
        h = [x['bce_val'] for x in j['historial']]; bien = (j['brazo'], j['semilla'], j['parametros'], j['mejor_epoca']) == (n, s, r.parametros, h.index(min(h)) + 1) and (len(h) == 80 or j['motivo_parada'] == 'paciencia')
        with np.load(A[2]) as z, np.load(E.ESCALADO_TESIS) as w: bien = bien and all(np.array_equal(z[k], w[k]) for k in ('mu', 'sd'))
    return None if bien else 'su registro no cuadra con lo esperado'


def construir_red(n):
    """La arquitectura vacía de una red, hecha con el código del entrenamiento."""
    import torch
    torch.set_num_threads(1); sys.path[:0] = [p for p in ('C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/src') if p not in sys.path]
    if CATALOGO[n].tipo == 'tesis': import brazos; return brazos.hacer_red(n, 32, 161)
    import redes_rg2, red_micro, entradas_rg as E                                        # redes_rg2 importa redes_rg y añade RG-S, RG-Sp, RG-B y LSTM2eg
    with np.load(E.PREP + 'filas_fin.npz') as z: return red_micro.CATALOGO[n](z['q9'])


def cargar(n, s):
    """Carga estricta: arquitectura, nombres y formas idénticos, y el número de parámetros que se entrenó."""
    r, A = CATALOGO[n], archivos(n, s)
    if r.tipo == 'regla': return None
    if r.tipo == 'tabla':
        import joblib
        m = joblib.load(A[0]); assert m.n_features_in_ == r.parametros and list(m.classes_) == [0, 1], (n, 'variables o clases distintas')
        if hasattr(m, 'n_jobs'): m.n_jobs = 1
        return m
    import torch
    red = construir_red(n); red.load_state_dict(torch.load(A[0], map_location='cpu'), strict=True); p = sum(x.numel() for x in red.parameters()); assert p == r.parametros, (n, s, 'parámetros', p)
    return red.eval()


def predecir(modelo, n, E, g):
    """Puntuación de cada fila en float64: logit en las redes, probabilidad en los modelos sin red y el rasgo sin escalar en la regla."""
    r = CATALOGO[n]
    if r.tipo == 'regla': return np.asarray(E['obi'][g], np.float64)
    if r.tipo == 'tabla': return modelo.predict_proba(np.asarray(E['tabla']))[:, 1].astype(np.float64)
    import torch, entradas_rg as X
    P = []
    with torch.inference_mode():
        for a in range(0, len(g), LOTE[r.tipo]):
            b = g[a:a + LOTE[r.tipo]]
            z = modelo(torch.from_numpy(X.entrada_tesis(E, b))) if r.tipo == 'tesis' else modelo(*map(torch.from_numpy, X.entrada_rg(E, b)), audit=True)['z']
            P.append(z.numpy())
    return np.concatenate(P).astype(np.float64)


# ---------------------------------------------------------------- un trabajo = una corrida en unos días. Se ejecuta en otro proceso
_cargadas = {}


def trabajo(n, s, huella, carpetas):
    """Puntuaciones de cada día. Vuelve a comprobar la huella al cargar. No escribe nada en disco."""
    if (n, s) not in _cargadas:
        A = archivos(n, s); assert not A or huella is None or sha(A[0]) == huella, 'pesos distintos de la huella'
        _cargadas.clear(); _cargadas[n, s] = cargar(n, s)
    P = []
    for c in carpetas:
        E = {f[:-4]: np.load(f'{c}/{f}', mmap_mode='r') for f in os.listdir(c) if f.endswith('.npy')}; P.append(predecir(_cargadas[n, s], n, E, np.asarray(E['g'])))
    return P
