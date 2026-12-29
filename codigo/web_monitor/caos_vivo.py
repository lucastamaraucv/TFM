"""
web_monitor/caos_vivo.py
========================
Análisis del caos EN VIVO por temporalidad (2026-10-21) — lógica pura (numpy + http.client), sin FastAPI, probada en prueba_caos_vivo.py.

Velas de BTCUSDT (Binance spot, API pública de datos de mercado, sin credenciales) de la temporalidad elegida (1 s … 1 semana); la última
puede estar EN CURSO (lectura provisional, se mueve dentro de la vela). Para cada vela:
  PE60  entropía de permutación (d = 4) de los últimos 60 rendimientos: misma regla que code/cloud/caos_indicadores.pe_movil;
  vol60 desviación (ddof = 1) de los últimos 60 rendimientos: como F0_4 (pandas rolling(60).std()).
Cortes de los terciles (orden/medio/desorden y calma/media/agitada):
  1 min  CONGELADOS en D b0 (plans/PREREG_H_REGIMEN.md) → la celda da la AUC MEDIDA de ExtraTrees en minutos así
         (logs_cloud/caos/CAOS_VS_VOL_D.json): la aguja se mueve en vivo;
  resto  RELATIVOS: terciles de las velas anteriores de esa misma temporalidad (sin la actual); no hay AUC por celda medida, así que la
         aguja muestra la AUC de dirección MEDIDA en esa temporalidad (static/playground/mapa_direccion.json) o «sin medida».
Diferencias declaradas: en vivo se usa el precio de CIERRE de cada vela (operaciones), no el medio del libro, y los cortes de 1 min son de
2023. Es una lectura del régimen, no una predicción de dirección.
"""
from __future__ import annotations

import gzip
import http.client
import json
import math
import threading
import time

import numpy as np

HOST = "data-api.binance.vision"
RUTA_VELAS = "/api/v3/klines?symbol=BTCUSDT&interval={tf}&limit={n}"
# mercado → (servidor, ruta de velas, máximo de velas por petición) — API pública de datos de mercado, sin credenciales
MERCADOS = {"spot": ("data-api.binance.vision", "/api/v3/klines", 1000), "futuros": ("fapi.binance.com", "/fapi/v1/klines", 1500)}
FUENTE = "Binance spot BTCUSDT (API pública de datos de mercado)"
# temporalidad → (categoría, duración en ms, segundos entre lecturas en vivo)
TEMPORALIDADES = {
    "1s": ("Segundos", 1_000, 1.0), "1m": ("Minutos", 60_000, 2.0), "5m": ("Minutos", 300_000, 3.0), "15m": ("Minutos", 900_000, 3.0),
    "1h": ("Horas", 3_600_000, 3.0), "2h": ("Horas", 7_200_000, 3.0), "4h": ("Horas", 14_400_000, 3.0),
    "1d": ("Días", 86_400_000, 3.0), "1w": ("Días", 604_800_000, 3.0),
}
# AUC de dirección MEDIDA por temporalidad (resumen de static/playground/mapa_direccion.json; None = no medida o no confirmada)
REFERENCIA_AUC = {
    "1s": (0.816, "a 1 s con el libro de futuros; medido en un solo día, no robusto"),
    "1m": (0.576, "a 1 min con el libro de órdenes; la aguja usa el régimen medido"),
    "5m": (None, "solo con el precio no se detectó señal a 5 min"),
    "15m": (0.534, "solo con el precio; confirmado en el mes reservado"),
    "1h": (0.543, "solo con el precio; 0,538 en el periodo reservado"),
    "2h": (0.547, "solo con el precio; E20-A0C 0,560 en 7 bloques"),
    "4h": (None, "no medida en el proyecto"),
    "1d": (None, "no confirmada en 2022–2026"),
    "1w": (None, "señal débil, sin potencia"),
}
CORTES_PE = (0.93158, 0.95064)            # terciles de PE60 en D b0 (congelados; solo 1 min)
CORTES_VOL = (0.00031065, 0.00047089)     # terciles de vol60 en D b0 (congelados; solo 1 min)
TERCILES = ("baja", "media", "alta")
VENTANA = 60
PEDIR = 1000                              # velas pedidas (máximo de la API): historia para los terciles relativos
MOSTRAR = 240                             # velas que se devuelven para dibujar
ESTELA = 60                               # puntos de la trayectoria en el mapa de régimen


def patrones(x: np.ndarray, d: int) -> np.ndarray:
    """Índice del patrón ordinal de cada ventana x[i−d+1 … i]; −1 si hay NaN (copia de caos_indicadores.patrones)."""
    n = len(x); out = np.full(n, -1, np.int64)
    if n < d: return out
    W = np.lib.stride_tricks.sliding_window_view(x, d); ok = np.isfinite(W).all(1)
    R = np.argsort(np.argsort(W + 1e-15 * np.arange(d), 1), 1)
    cod = np.zeros(len(W), np.int64)
    for j in range(d): cod = cod * d + R[:, j]
    _, inv = np.unique(cod, return_inverse=True); out[d - 1:][ok] = inv.reshape(-1)[ok]; return out


def pe_movil(x: np.ndarray, d: int = 4, w: int = VENTANA) -> np.ndarray:
    """PE normalizada de los últimos w patrones (causal: solo velas ≤ i) (copia de caos_indicadores.pe_movil)."""
    c = patrones(x, d); n = len(x); K = math.factorial(d); out = np.full(n, np.nan); cnt = np.zeros(K); cola = []
    for i in range(n):
        if c[i] >= 0: cnt[c[i]] += 1; cola.append(c[i])
        else: cola.append(-1)
        if len(cola) > w:
            v = cola.pop(0)
            if v >= 0: cnt[v] -= 1
        t = cnt.sum()
        if t >= w * 0.8:
            p = cnt[cnt > 0] / t; out[i] = -(p * np.log(p)).sum() / math.log(K)
    return out


def vol_movil(r: np.ndarray, w: int = VENTANA) -> np.ndarray:
    """Desviación (ddof = 1) de los últimos w rendimientos; NaN si falta alguno (pandas rolling(w, min_periods=w).std())."""
    out = np.full(len(r), np.nan)
    if len(r) >= w: out[w - 1:] = np.lib.stride_tricks.sliding_window_view(r, w).std(axis=1, ddof=1)
    return out


_hilo = threading.local()


def pedir(host: str, ruta: str, timeout: float = 8.0) -> bytes:
    """GET con conexión HTTPS PERSISTENTE por hilo y servidor (≈ 0,3 s frente a ≈ 2 s abriendo una nueva) y gzip; reintenta una vez."""
    if not hasattr(_hilo, "conexiones"): _hilo.conexiones = {}
    for intento in (0, 1):
        c = _hilo.conexiones.get(host)
        if c is None: c = _hilo.conexiones[host] = http.client.HTTPSConnection(host, timeout=timeout)
        try:
            c.request("GET", ruta, headers={"Accept-Encoding": "gzip", "Connection": "keep-alive"})
            r = c.getresponse(); cuerpo = r.read()
            if r.status != 200: raise ValueError(f"Binance respondió {r.status}")
            return gzip.decompress(cuerpo) if r.getheader("Content-Encoding") == "gzip" else cuerpo
        except (http.client.HTTPException, OSError):
            c.close(); _hilo.conexiones.pop(host, None)
            if intento: raise
    raise OSError("sin respuesta de Binance")


def _suma_movil(m: np.ndarray, w: int) -> np.ndarray:
    """Suma de las últimas w posiciones (incluida la actual; menos al principio), exacta para enteros."""
    cs = np.concatenate(([0.0], np.cumsum(m, dtype=np.float64))); i = np.arange(len(m))
    return cs[i + 1] - cs[np.maximum(0, i + 1 - w)]


def pe_rapida(x: np.ndarray, d: int = 4, w: int = VENTANA) -> np.ndarray:
    """Igual que pe_movil pero VECTORIZADA (sumas acumuladas por patrón): millones de velas en ~1 s (prueba_caos_vivo.py)."""
    c = patrones(x, d); K = math.factorial(d); t = _suma_movil(c >= 0, w); H = np.zeros(len(x)); tt = np.where(t > 0, t, 1.0)
    for k in range(K):
        p = _suma_movil(c == k, w) / tt
        H -= np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    return np.where(t >= w * 0.8, H / math.log(K), np.nan)


def vol_rapida(r: np.ndarray, w: int = VENTANA, bloque: int = 200_000) -> np.ndarray:
    """Igual que vol_movil, por bloques (no crea una matriz n × w de golpe)."""
    out = np.full(len(r), np.nan)
    for a in range(w - 1, len(r), bloque):
        b = min(len(r), a + bloque); out[a:b] = np.lib.stride_tricks.sliding_window_view(r[a - w + 1:b], w).std(axis=1, ddof=1)
    return out


def agregar(t: np.ndarray, o, h, l, c, v, periodo_ms: int, origen_ms: int = 0):
    """Velas de la base → velas de periodo_ms (apertura alineada a origen_ms): o = primera, h = máx, l = mín, c = última, v = suma."""
    if len(t) == 0: return t, o, h, l, c, v
    cubo = (t - origen_ms) // periodo_ms; ini = np.flatnonzero(np.r_[True, cubo[1:] != cubo[:-1]]); fin = np.r_[ini[1:], len(t)] - 1
    return (cubo[ini] * periodo_ms + origen_ms, o[ini], np.maximum.reduceat(h, ini), np.minimum.reduceat(l, ini), c[fin], np.add.reduceat(v, ini))


# ---------- AUC medida por régimen en CADA temporalidad (fuera de muestra, con toda la historia en memoria) ----------
RASGOS_PRECIO = ("ret 1", "ret 5", "ret 15", "ret 60", "vol60", "PE60")
FRAC_PRUEBA, MIN_CELDA, MIN_GLOBAL = 0.3, 100, 60          # velas de prueba mínimas para dar una AUC (celda / global)


def rasgos_precio(c: np.ndarray, pe: np.ndarray, vol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rasgos CAUSALES de cada vela (rendimientos de 1/5/15/60 velas, vol60, PE60) y la dirección de la vela SIGUIENTE (±1; 0 = sin cambio).
    Las dos últimas velas no tienen etiqueta (la última está en curso)."""
    lc = np.log(c); n = len(c)
    def ret(k):
        out = np.full(n, np.nan)
        if n > k: out[k:] = lc[k:] - lc[:-k]
        return out
    X = np.column_stack([ret(1), ret(5), ret(15), ret(60), vol, pe])
    y = np.full(n, np.nan)
    if n > 2: y[:-2] = np.sign(lc[1:-1] - lc[:-2])
    return X, y


def logistica(Z: np.ndarray, y: np.ndarray, iters: int = 30, l2: float = 1e-3) -> np.ndarray:
    """Regresión logística (IRLS con intercepto y una L2 mínima); y booleano. Devuelve [b0, b1, …]."""
    A = np.column_stack([np.ones(len(Z)), Z]); w = np.zeros(A.shape[1]); R = l2 * np.eye(A.shape[1]); R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30))); W = p * (1 - p) + 1e-9
        paso = np.linalg.solve(A.T @ (A * W[:, None]) + R, A.T @ (y - p) - R @ w); w += paso
        if np.abs(paso).max() < 1e-8: break
    return w


def auc_rangos(y: np.ndarray, s: np.ndarray) -> float:
    """AUC de Mann-Whitney con rangos promedio en los empates (como sklearn.metrics.roc_auc_score)."""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    fin = np.cumsum(cnt); rango = (fin - (cnt - 1) / 2.0)[inv.reshape(-1)]
    return float((rango[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def se_auc(a: float, n1: int, n0: int) -> float:
    """Error estándar aproximado de Hanley y McNeil (supone velas independientes: es optimista con autocorrelación)."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt(max(0.0, (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))))


def tabla_auc(t: np.ndarray, c: np.ndarray, pe: np.ndarray, vol: np.ndarray, cp, cv) -> dict | None:
    """Logística con el precio entrenada en el 70 % ANTIGUO de la historia y medida en el 30 % RECIENTE: AUC global y por celda
    (tercil de volatilidad × tercil de entropía, con los mismos cortes que la lectura en vivo). None si no hay velas suficientes."""
    X, y = rasgos_precio(c, pe, vol); ok = np.isfinite(X).all(1) & np.isfinite(y) & (y != 0)
    idx = np.flatnonzero(ok)
    if len(idx) < 250: return None
    corte = idx[int(len(idx) * (1 - FRAC_PRUEBA))]; tr, te = idx[idx < corte], idx[idx >= corte]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    w = logistica((X[tr] - mu) / sd, y[tr] > 0)
    s = ((X[te] - mu) / sd) @ w[1:] + w[0]; yt = y[te] > 0
    def medir(m, minimo=MIN_CELDA):
        n1 = int(yt[m].sum()); n0 = int(m.sum()) - n1
        if m.sum() < minimo or n1 < 15 or n0 < 15: return {"n": int(m.sum()), "auc": None, "se": None}
        a = auc_rangos(yt[m], s[m]); return {"n": int(m.sum()), "auc": a, "se": se_auc(a, n1, n0)}
    tv, tp = np.digitize(vol[te], cv), np.digitize(pe[te], cp)
    return {"metodo": "logística con el precio (rendimientos de 1, 5, 15 y 60 velas, vol60, PE60) entrenada en el 70 % antiguo de la "
                      "historia y medida en el 30 % reciente; error estándar aproximado (Hanley-McNeil, optimista)",
            "global": medir(np.ones(len(te), bool), MIN_GLOBAL), "celdas": [[medir((tv == a) & (tp == b)) for b in range(3)] for a in range(3)],
            "n_entreno": int(len(tr)), "n_prueba": int(len(te)), "prueba_desde_ms": int(t[corte]),
            "modelo": {"mu": mu.tolist(), "sd": sd.tolist(), "w": [float(x) for x in w]},
            "pesos": dict(zip(("intercepto",) + RASGOS_PRECIO, (round(float(x), 4) for x in w)))}


def prob_precio(c: np.ndarray, pe: np.ndarray, vol: np.ndarray, modelo: dict | None) -> np.ndarray:
    """p(la vela SIGUIENTE cierra por encima de esta) de cada vela con el modelo de precio de tabla_auc (rasgos causales de la vela i);
    NaN donde faltan rasgos o no hay modelo. Es la predicción que la página dibuja (abanico y ✓/✗) en todas las temporalidades."""
    p = np.full(len(c), np.nan)
    if not modelo or len(c) == 0: return p
    X, _ = rasgos_precio(c, pe, vol); ok = np.isfinite(X).all(1)
    if ok.any():
        Z = (X[ok] - np.asarray(modelo["mu"])) / np.asarray(modelo["sd"]); w = np.asarray(modelo["w"])
        p[ok] = 1 / (1 + np.exp(-np.clip(Z @ w[1:] + w[0], -30, 30)))
    return p


def leer_velas(tf: str, n: int = PEDIR, timeout: float = 8.0) -> dict:
    """Velas OHLCV (t = apertura en ms); en_curso = la última aún no cerró (su cierre es el último precio)."""
    if tf not in TEMPORALIDADES: raise ValueError(f"temporalidad no soportada: {tf}")
    v = json.loads(pedir(HOST, RUTA_VELAS.format(tf=tf, n=n), timeout))
    if len(v) < VENTANA + 5: raise ValueError("Binance devolvió pocas velas")
    col = lambda k: np.array([float(x[k]) for x in v])
    return {"t": np.array([x[0] for x in v], np.int64), "o": col(1), "h": col(2), "l": col(3), "c": col(4), "v": col(5),
            "en_curso": v[-1][6] >= time.time() * 1000}


def analisis(tf: str, K: dict, tabla: dict) -> dict:
    """Régimen del caos por vela y lectura actual. `tabla` = CAOS_VS_VOL_D.json['tabla'] (solo se usa a 1 min)."""
    n = len(K["c"]); r = np.r_[np.nan, np.diff(np.log(K["c"]))]
    pe, vol = pe_movil(r), vol_movil(r)
    ok = np.isfinite(pe) & np.isfinite(vol)
    hist = ok.copy(); hist[-1] = False                                       # historia = velas anteriores a la actual
    if tf == "1m":
        cp, cv, tipo = CORTES_PE, CORTES_VOL, "congelados: terciles del desarrollo de 2023 (D b0)"
    else:
        cp = tuple(np.quantile(pe[hist], [1 / 3, 2 / 3]).tolist()); cv = tuple(np.quantile(vol[hist], [1 / 3, 2 / 3]).tolist())
        tipo = f"relativos: terciles de las {int(hist.sum())} velas anteriores de {tf}"
    tp, tv = np.digitize(pe, cp), np.digitize(vol, cv)
    calma = ok & (vol <= cv[0]) & (pe <= cp[0])
    medida = tf == "1m"
    auc = np.array([tabla[f"vol {TERCILES[a]}"]["celdas"][b][1] if (k and medida) else np.nan for a, b, k in zip(tv, tp, ok)])
    i = n - 1
    if not ok[i]: raise ValueError("faltan velas para la ventana de 60")
    racha = 0
    while i - racha >= 0 and ok[i - racha] and tv[i - racha] == tv[i] and tp[i - racha] == tp[i]: racha += 1
    s = slice(max(0, n - MOSTRAR), n); e = slice(max(0, n - ESTELA), n)
    lim = lambda x, dec: [None if not np.isfinite(v) else round(float(v), dec) for v in x]
    ejes = lambda x, c: [float(min(np.nanpercentile(x[hist], 1), c[0])), float(max(np.nanpercentile(x[hist], 99), c[1]))]
    ref_auc, ref_txt = REFERENCIA_AUC[tf]
    return {
        "tf": tf, "categoria": TEMPORALIDADES[tf][0], "intervalo_ms": TEMPORALIDADES[tf][1], "fuente": FUENTE,
        "en_curso": bool(K["en_curso"]), "cierre_ms": int(K["t"][i]) + TEMPORALIDADES[tf][1],
        "cortes": {"pe60": list(cp), "vol60_bp": [c * 1e4 for c in cv], "tipo": tipo},
        "auc_medida_por_celda": medida, "referencia": {"auc": ref_auc, "texto": ref_txt},
        "ejes": {"pe60": ejes(pe, cp), "vol60_bp": [x * 1e4 for x in ejes(vol, cv)]},
        "velas": {"t": (K["t"][s] // 1000).tolist(), "o": K["o"][s].tolist(), "h": K["h"][s].tolist(), "l": K["l"][s].tolist(),
                  "c": K["c"][s].tolist(), "v": lim(K["v"][s], 4)},
        "pe60": lim(pe[s], 4), "vol60_bp": lim(vol[s] * 1e4, 3), "calma": calma[s].astype(int).tolist(), "auc": lim(auc[s], 4),
        "estela": {"pe60": lim(pe[e], 4), "vol60_bp": lim(vol[e] * 1e4, 3)},
        "ahora": {
            "t": int(K["t"][i]), "precio": float(K["c"][i]), "pe60": float(pe[i]), "vol60_bp": float(vol[i] * 1e4),
            "tercil_pe": TERCILES[tp[i]], "tercil_vol": TERCILES[tv[i]], "calma": bool(calma[i]),
            "auc": float(auc[i]) if medida else None,
            "n_celda": int(tabla[f"vol {TERCILES[tv[i]]}"]["celdas"][tp[i]][0]) if medida else None,
            "pct_pe": float((pe[hist] <= pe[i]).mean() * 100), "pct_vol": float((vol[hist] <= vol[i]).mean() * 100),
            "racha": int(racha), "calma_ult60": float(calma[max(0, n - 60):].mean() * 100),
            "cambio_60_pct": float((K["c"][i] / K["c"][max(0, i - 60)] - 1) * 100),
        },
    }
