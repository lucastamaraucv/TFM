"""Lee un día grabado (btc_100ms_AAAA-MM-DD.sqlite) y lo devuelve con el mismo formato que usa RG.
rejilla(ruta) → [864 001, 14] float32, fila k = borde 100·k ms desde las 00:00 UTC (NaN donde falta). segundos(ruta) → columnas de los 10 rasgos por segundo."""
import sqlite3, sys, pathlib
import numpy as np
from rejilla_100ms import CANALES, NT, desempaquetar


def abrir(ruta): return sqlite3.connect(f'{pathlib.Path(ruta).resolve().as_uri()}?mode=ro', uri=True)


def rejilla(ruta):
    c = abrir(ruta); A = np.full((864_001, len(CANALES)), np.nan, np.float32); t0 = None
    for t, b in c.execute('SELECT t_ms, datos FROM tramos_100ms ORDER BY t_ms'):
        if t0 is None: t0 = t//86_400_000*86_400_000
        k = (t - t0)//100; X = desempaquetar(b); a = max(0, NT - 1 - k); A[k - NT + 1 + a:k + 1] = X[a:]
    c.close(); sig = pathlib.Path(ruta).with_name(f'btc_100ms_{np.datetime64(t0 + 86_400_000, "ms").astype("datetime64[D]")}.sqlite') if t0 is not None else None
    if sig is not None and sig.exists():                                                                 # el último segundo del día (T = 24:00:00) está en el archivo del día siguiente
        c = abrir(sig); r = c.execute('SELECT datos FROM tramos_100ms WHERE t_ms = ?', (t0 + 86_400_000,)).fetchone(); c.close()
        if r: A[-NT:] = desempaquetar(r[0])
    return A


def segundos_ok(ruta):
    """[86 401] bool por segundo del día: True si sus 10 tramos están completos y sin sucesos tardíos. Una ventana solo se usa si TODOS sus segundos son True."""
    c = abrir(ruta); q = c.execute('SELECT t_ms, ok FROM tramos_100ms').fetchall(); c.close(); t = np.array([x[0] for x in q], np.int64); v = np.zeros(86_401, bool); v[(t - t.min()//86_400_000*86_400_000)//1000] = [bool(x[1]) for x in q]; return v


def segundos(ruta):
    c = abrir(ruta); q = c.execute('SELECT * FROM vivo_fut_rasgos_1s ORDER BY t_ms'); n = [d[0] for d in q.description]; f = q.fetchall(); c.close(); return {k: np.array([x[i] for x in f]) for i, k in enumerate(n)}


def pe60_entrenamiento(t_ms, mid):
    """pe60 como lo recibieron RG, A0, CTX y CS al entrenar: caos_vivo.pe_rapida(precio medio) del día completo (NaN donde falta el segundo). La columna pe60 guardada usa r1 y NO es equivalente.
    Hay que calcularlo en la laptop, con C:/venvs/tialifms y C:/tscmp/codigo/web_monitor/caos_vivo.py: los empates dependen de la versión de numpy."""
    sys.path.insert(0, 'C:/tscmp/codigo/web_monitor'); import caos_vivo as CV
    t = np.asarray(t_ms, np.int64); g = (t - t[0]//86_400_000*86_400_000)//1000; assert g.min() >= 0 and g.max() <= 86_400, 'un solo día'
    M = np.full(86_401, np.nan); M[g] = np.array([np.nan if x is None else x for x in mid], np.float64); return CV.pe_rapida(M).astype(np.float32)[g]


if __name__ == '__main__': A = rejilla(sys.argv[1]); print('tramos con datos:', int(np.isfinite(A[:, 0]).sum()), 'de', len(A))
