"""Reglas comunes de los cuatro protocolos sellados: día válido, filas elegibles, pe60, AUC y remuestreo.
Funciones puras: no leen la base de datos ni conocen ninguna red."""
import sys
import numpy as np
sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import caos_vivo as CV

SEG_DIA, MS_DIA, T = 86_400, 86_400_000, 32
MIN_SEGUNDOS = 77_760                                  # 90 % de un día
RASGOS = ('r1', 'r5', 'r30', 'vol60', 'obi', 'dmic', 'tfi', 'ask_rel', 'spr', 'pe60')
I_PE = RASGOS.index('pe60')


def dia_utc(t_ms):
    return np.asarray(t_ms, np.int64) // MS_DIA


def _tramo_ok(t, dup):
    """Verdadero en la fila i si las T filas que acaban en i son segundos consecutivos del mismo día y ninguna está duplicada."""
    n, ok = len(t), np.zeros(len(t), bool)
    if n >= T:
        paso = np.r_[False, (np.diff(t) == 1000) & (np.diff(dia_utc(t)) == 0)]
        c, d = np.r_[0, np.cumsum(~paso)], np.r_[0, np.cumsum(dup)]
        i = np.arange(T - 1, n)
        ok[i] = (c[i + 1] - c[i - T + 2] == 0) & (d[i + 1] - d[i - T + 1] == 0)
    return ok


def duplicados(t):
    ig = np.r_[False, np.diff(t) == 0]
    return ig | np.r_[ig[1:], False]


def cobertura(t, valido1):
    """{día: (segundos distintos, tiene ventana contigua con etiqueta válida)}. Usa solo tiempos e indicador de validez."""
    t = np.asarray(t, np.int64); v = np.asarray(valido1, bool); d = dia_utc(t); ok = _tramo_ok(t, duplicados(t)) & v
    return {int(k): (int(len(np.unique(t[d == k]))), bool(ok[d == k].any())) for k in np.unique(d)}


def dias_validos(cob, desde, n, hasta):
    """Primeros n días válidos desde `desde`, solo entre los días UTC ya terminados (< hasta)."""
    return [k for k in sorted(cob) if desde <= k < hasta and cob[k][0] >= MIN_SEGUNDOS and cob[k][1]][:n]


def rehacer_pe60(t, mid):
    """pe60 como en el entrenamiento: pe_rapida(precio medio) por día UTC completo, con NaN donde falta el segundo."""
    t = np.asarray(t, np.int64); out = np.full(len(t), np.nan, np.float32); d = dia_utc(t)
    for k in np.unique(d):
        m = d == k; s = ((t[m] - k*MS_DIA)//1000).astype(int); g = np.full(SEG_DIA, np.nan)
        g[s] = np.asarray(mid, np.float64)[m]; out[m] = CV.pe_rapida(g, 4, 60).astype(np.float32)[s]
    return out


def elegibles(t, X, d1, valido1, dias):
    """Filas que puntúan y motivos de exclusión por día. X sin escalar."""
    t = np.asarray(t, np.int64); d = dia_utc(t); dup = duplicados(t); d1 = np.asarray(d1, np.float64); n = len(t)
    assert X.shape == (n, len(RASGOS)) and (np.diff(t) >= 0).all() and (t % 1000 == 0).all()
    cont = _tramo_ok(t, dup)
    f = np.r_[0, np.cumsum(~np.isfinite(X).all(1))]; i = np.arange(n); fin = f[i + 1] - f[np.maximum(0, i + 1 - T)] == 0
    sig = np.r_[(np.diff(t) == 1000) & (np.diff(d) == 0) & ~dup[1:], False]
    etq = np.asarray(valido1, bool) & np.isfinite(d1)
    mov = etq & (d1 != 0); en = np.isin(d, list(dias)); ok = en & cont & fin & sig & mov
    y = d1 > 0
    inf = {int(k): {'segundos': int(len(np.unique(t[m]))), 'sin_32_seguidos': int((m & ~cont).sum()), 'rasgo_no_finito': int((m & cont & ~fin).sum()),
                    'sin_segundo_siguiente': int((m & cont & fin & ~sig).sum()), 'sin_etiqueta': int((m & cont & fin & sig & ~etq).sum()),
                    'sin_cambio': int((m & cont & fin & sig & etq & ~mov).sum()), 'filas': int((m & ok).sum()), 'subidas': int((m & ok & y).sum()),
                    'bajadas': int((m & ok & ~y).sum())} for k in dias for m in [d == k]}
    return np.flatnonzero(ok), y.astype(np.float64), inf


# --------------------------------------------------------------------------------------------- AUC y remuestreo
def auc(y, p):
    """AUC con empates a un medio."""
    U, a, b = matriz_dias(p, y, np.zeros(len(y), int), 1); return float(U[0, 0]/(a[0]*b[0])) if a[0] and b[0] else float('nan')


def matriz_dias(p, y, dp, nd):
    """U[i, j] = pares (subida del día i, bajada del día j) bien ordenados, con empates a un medio."""
    p = np.asarray(p, np.float64); o = np.argsort(p, kind='mergesort'); s = p[o]; g = np.r_[0, np.cumsum(s[1:] != s[:-1])]
    d, pos, ng = np.asarray(dp)[o], np.asarray(y)[o] == 1, int(g[-1]) + 1; U = np.empty((nd, nd))
    for j in range(nd):
        c = np.bincount(g, (d == j) & ~pos, ng); v = np.cumsum(c) - .5*c; U[:, j] = np.bincount(d[pos], v[g[pos]], nd)
    return U, np.bincount(d[pos], minlength=nd).astype(float), np.bincount(d[~pos], minlength=nd).astype(float)


def pesos_dias(nd, B, semilla):
    """Días completos con reemplazo (protocolo del 04/12)."""
    r = np.random.default_rng(semilla); return np.stack([np.bincount(r.integers(0, nd, nd), minlength=nd) for _ in range(B)]).astype(float)


def pesos_circular(nd, B, semilla, bloque=2):
    """Bloques circulares de días válidos consecutivos (protocolos del 20/12 y del 22/12)."""
    r = np.random.default_rng(semilla); W = np.zeros((B, nd)); nb = int(np.ceil(nd/bloque))
    for b in range(B):
        q = (r.integers(0, nd, nb)[:, None] + np.arange(bloque)).ravel()[:nd] % nd; W[b] = np.bincount(q, minlength=nd)
    return W


def replicas(p, y, dp, nd, W):
    """AUC de cada réplica. NaN si la réplica se queda con una sola clase."""
    U, a, b = matriz_dias(p, y, dp, nd); den = (W @ a)*(W @ b)
    with np.errstate(invalid='ignore', divide='ignore'): return np.where(den > 0, ((W @ U)*W).sum(1)/den, np.nan)


def intervalo(d, conf):
    """Percentiles centrales sobre las réplicas útiles, y cuántas se descartaron."""
    q = (100 - conf)/2; u = d[np.isfinite(d)]; return [float(v) for v in np.percentile(u, [q, 100 - q])], int(len(d) - len(u))


def volatilidad_dia(t, mid, k):
    """Raíz de la suma de cuadrados de los retornos logarítmicos de un segundo del día k, sin cruzar huecos."""
    m = dia_utc(t) == k; tt, x = np.asarray(t)[m], np.asarray(mid, np.float64)[m]
    c = (np.diff(tt) == 1000) & np.isfinite(x[1:]) & np.isfinite(x[:-1]) & (x[1:] > 0) & (x[:-1] > 0)
    return float(np.sqrt((np.log(x[1:][c]/x[:-1][c])**2).sum()))
