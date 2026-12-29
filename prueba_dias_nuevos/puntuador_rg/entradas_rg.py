"""Un archivo diario del grabador de 100 ms → las mismas entradas que vieron las redes al entrenar.
Las transformaciones y los escalados son los de C:/tscmp/ext_micro (se importan, no se copian). Aquí solo está la lectura y el filtro de valores finitos.
Rejilla del día: fila k = borde a 100·k ms desde las 00:00 UTC. El segundo g usa las filas 10g − 9 … 10g."""
import json, os, pathlib, sqlite3, sys
import numpy as np

FUENTE_GRABADOR = '<CARPETA_DEL_AUTOR>/M-IA/M-IA/TFM/DATOS_100MS/fuente'
sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/codigo/web_monitor', 'C:/tscmp/codigo/cloud']; sys.path.append(FUENTE_GRABADOR)
import caos_vivo, datos_micro, tia1s_modelo as TM
from preparar_fino2 import canales2
from preparar_seg import seg
from rejilla_100ms import CANALES, NT, desempaquetar
from reglas_rg import MS_DIA, SEG_DIA, inicio_ms

PREP, ESCALADO_TESIS = 'C:/datos_tslif/micro_prep/', 'C:/tscmp/out/todos/A_s20261022/escalado.npz'
ARCHIVOS_ESCALADO = [PREP + f for f in ('x21.json', 'fino2.json', 'filas.npz', 'filas_fin.npz', 'qf.npy')] + [ESCALADO_TESIS]
RASGOS = TM.RASGOS; I_PE, I_OBI = RASGOS.index('pe60'), RASGOS.index('obi'); NK = 10*SEG_DIA + 1
assert tuple(CANALES) == tuple(datos_micro.C), 'el grabador y el entrenamiento no nombran igual los 14 canales'


def archivo(carpeta, dia):
    return f'{carpeta}/btc_100ms_{dia}.sqlite'


def consultar(ruta, *consultas):
    """Solo lectura de un archivo cerrado: no crea archivos auxiliares ni lo bloquea."""
    c = sqlite3.connect(pathlib.Path(ruta).resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    try: return [c.execute(q).fetchall() for q in consultas]
    finally: c.close()


def segundo_del_dia(t_ms, dia):
    t = np.array(t_ms, np.int64).reshape(-1) - inicio_ms(dia); assert ((t >= 0) & (t < MS_DIA) & (t % 1000 == 0)).all(), f'{dia}: hay tiempos fuera del día o que no son segundos enteros'
    return t//1000


def leer_tiempos(ruta, dia):
    """Lo único que se puede mirar antes de abrir: marcas de tiempo, `ok` y validez de la etiqueta. Un valor por segundo del día."""
    a, b = consultar(ruta, 'SELECT t_ms, ok FROM tramos_100ms', "SELECT t_ms, valido1 FROM vivo_fut_rasgos_1s WHERE fuente = 'vivo'")
    ga, gb = segundo_del_dia([x[0] for x in a], dia), segundo_del_dia([x[0] for x in b], dia); ok, valido1 = np.zeros((2, SEG_DIA), bool)
    ok[ga], valido1[gb] = [x[1] == 1 for x in a], [x[1] == 1 for x in b]
    return {'unico': (np.bincount(ga, minlength=SEG_DIA) == 1) & (np.bincount(gb, minlength=SEG_DIA) == 1), 'ok': ok, 'valido1': valido1}


def leer_dia(ruta, dia):
    """Tiempos más precio medio, nueve rasgos (sin la columna pe60 grabada), etiqueta y rejilla de 100 ms, sin rellenar nada (NaN donde falta)."""
    D = leer_tiempos(ruta, dia); nueve = [r for r in RASGOS if r != 'pe60']
    s, m, canales = consultar(ruta, f"SELECT t_ms, d1, mid, {', '.join(nueve)} FROM vivo_fut_rasgos_1s WHERE fuente = 'vivo'", 'SELECT t_ms, datos FROM tramos_100ms', "SELECT valor FROM meta WHERE clave = 'canales_100ms'")
    assert canales == [(','.join(CANALES),)], f'{dia}: el archivo declara otros canales'
    M = np.full((SEG_DIA, 2 + len(nueve)), np.nan); M[segundo_del_dia([x[0] for x in s], dia)] = np.array([x[1:] for x in s], np.float64).reshape(-1, M.shape[1])
    A = np.full((NK, len(CANALES)), np.nan, np.float32)
    for g, x in zip(segundo_del_dia([x[0] for x in m], dia).tolist(), m):
        X, k = desempaquetar(x[1]), 10*g; a = max(0, NT - 1 - k); A[k - NT + 1 + a:k + 1] = X[a:]               # en 00:00:00 solo un borde es de este día
    return D | {'d1': M[:, 0], 'mid': M[:, 1], 'rasgos': M[:, 2:].astype(np.float32), 'rejilla': A}


def cargar_escalas():
    """Medias, desviaciones y cuantiles guardados en el entrenamiento, con el tipo numérico con que se usaron."""
    j, f = (json.load(open(PREP + n, encoding='utf-8')) for n in ('x21.json', 'fino2.json'))
    with np.load(PREP + 'filas.npz') as z: mu, sd = z['mu'], z['sd']
    with np.load(ESCALADO_TESIS) as z: mt, st = z['mu'], z['sd']
    return {'diez': (mu, sd), 'diez_tesis': (mt, st), 'once': (np.array(j['media']), np.array(j['desv'])), 'fino': (np.array(f['media'], np.float32), np.array(f['desv'], np.float32))}


def escalar(x, media_desv, tipo):
    m, s = media_desv; return np.clip(np.nan_to_num((x - m)/s), -6, 6).astype(tipo)


def construir(D, escalas):
    """Rasgos crudos → entradas escaladas de todo el día. `finito` se decide ANTES de escalar; los huecos que quedan a cero nunca entran en una fila elegible."""
    with np.errstate(invalid='ignore', divide='ignore'):
        pe = caos_vivo.pe_rapida(D['mid'], 4, 60).astype(np.float32); diez = np.insert(D['rasgos'], I_PE, pe, axis=1); once = seg(D['rejilla'])[:SEG_DIA]; tramos = canales2(D['rejilla'])
        fk = np.isfinite(D['rejilla']).all(1) & np.isfinite(tramos).all(1); fs = fk[1:].reshape(SEG_DIA, 10).all(1)   # segundo g ≥ 1 = filas 10g − 9 … 10g
        diez_f, once_f = np.isfinite(diez).all(1), np.isfinite(once).all(1); finito = diez_f & once_f & np.r_[False, fs[:-1]]
        x21 = np.hstack([TM.aplicar_escalado(diez, *escalas['diez'], TM.CLIP_Z), escalar(once, escalas['once'], np.float32)])
        return {'finito': finito, 'x21': x21, 'diez_tesis': TM.aplicar_escalado(diez, *escalas['diez_tesis'], TM.CLIP_Z), 'fino': escalar(tramos, escalas['fino'], np.float16), 'obi': diez[:, I_OBI]}


def tabla(E, rejilla, g):
    """Las 113 variables de los modelos sin red, como en C:/tscmp/ext_rg_tesis/tabulares_rg.py."""
    with np.errstate(invalid='ignore', divide='ignore'): return np.hstack([E['x21'][g], np.nan_to_num(datos_micro.resumenes(rejilla, g)[0])]).astype(np.float32)


# ---------------------------------------------------------------- lo que recibe cada tipo de red en las filas g
ATRAS = np.arange(-31, 1)


def entrada_rg(E, g):
    """21 canales × 32 s y 14 canales × los últimos 32 tramos de 100 ms."""
    return np.asarray(E['x21'][g[:, None] + ATRAS]), np.asarray(E['fino'][10*g[:, None] + ATRAS]).astype(np.float32)


def entrada_tesis(E, g):
    """161 canales × 32 s: los diez de la tesis con su escalado, los once de RG y los diez tramos de ese segundo."""
    w = g[:, None] + ATRAS; return np.concatenate([E['diez_tesis'][w], np.asarray(E['x21'][w])[..., 10:], np.asarray(E['fino'][10*w[..., None] + np.arange(-9, 1)]).reshape(*w.shape, 140).astype(np.float32)], -1)
