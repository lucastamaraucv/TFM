"""GRABADOR EN VIVO de la PC nueva (plans/PLAN_GRABADOR_VIVO_PC_NUEVA.md): libro al MEJOR NIVEL (bookTicker), operaciones agregadas (aggTrade) y,
como AMPLIACIÓN SELLADA, el libro por niveles (depth@100ms) de BTCUSDT en Binance USD-M por WebSocket; opcional, las liquidaciones como en l2v_grabador.
Pedido (2026-10-21): datos PROSPECTIVOS para la confirmación futura y la tubería para predecir en vivo con los rasgos del panel de 1 min. Binance ya no
publica bookTicker histórico desde 2024-04: el mejor nivel solo se tiene GRABÁNDOLO. Auditado por revisión en r339 (puntos 8 y 9; correcciones aplicadas).
Datos SELLADOS: nadie analiza lo grabado antes de la fecha de apertura del plan. Este programa solo GRABA; `estado` y el log cuentan mensajes, eventos,
huecos y tamaños, NUNCA precios ni rasgos.
Qué escribe (todo en C:, fuera de OneDrive):
  CRUDO   <dir>/<canal>/<AAAA-MM-DD>.jsonl.gz, un miembro gzip por minuto de RECEPCIÓN. Cada línea: {"r": ms de recepción (reloj local), "m": mensaje de
          Binance TAL CUAL} | {"r", "c": texto no reconocido} | {"r", "ev": conectado|cerrado|error|silencio_60s|reconexion|parada|error_snapshot, "info"}
          | depth: {"r", "snap": snapshot REST tal cual, "r_fin"} y {"r", "libro": punto de control del libro local al empezar el día UTC}.
          Los eventos son parte del dato: «no vi mensajes» no equivale a «no hubo». Con snapshots y puntos de control, cada día se RECONSTRUYE desde su crudo.
  RESUMEN por minuto de BINANCE (T // 60000) -> <dir>/<canal>/<dia>_1m.csv (fuente de verdad en disco) y PG btc_cloud.vivo_libro_1m / vivo_flujo_1m /
          vivo_prof_1m. Toda fila lleva `contaminado` (revisión r339: exclusión de ventanas contaminadas; ver ventana_limpia).
    libro: la MISMA aritmética de hl2h_bookticker.resumir_csv (CONGELADO: se importan ofi_incrementos y COLS_MIN), cadena del OFI en orden de llegada
           (también por las actualizaciones no válidas, como en el CSV). El OFI arranca de cero al empezar el día UTC (como el CSV diario) y tras cada
           reconexión (nunca a través de un hueco).
    flujo: la MISMA función cargar_pg_nuevo.filas_flujo sobre las operaciones del minuto, DEDUPLICADAS por id agregado (revisión r339).
    prof:  libro local con snapshot REST + continuidad U/u/pu + resincronización (procedimiento oficial de Binance) y PROXIES NETOS de adición/retirada
           por nivel cruzados con aggTrade (cantidad sin RPI `nq` si existe): Binance da cantidades AGREGADAS por nivel, no órdenes, así que no se
           identifican cancelaciones individuales ni vidas < 1 s (revisión r339). Familia prospectiva SEPARADA: no entra en la Fase 1 histórica.
    n = 0 / n_ops = 0 / n_ev = 0 con el proceso vivo marca AUSENCIA OBSERVACIONAL (no «mercado quieto»): contaminado = 1.
Hilos: 1 de CÁLCULO (el principal: parsea, resume, escribe y pide los snapshots REST) + 1 de E/S por WebSocket (bloqueado en recv, sin cálculo)
[+ 2 de E/S de liquidaciones]. Reconexión 1 -> 60 s (exponencial; vuelve a 1 tras > 120 s conectado); 60 s sin datos -> silencio_60s y reconexión;
una ruta que nunca dio datos se cambia por la siguiente de URLS (una que sí dio, tras 5 intentos seguidos sin datos).
Guardas: fichero PARAR PERSISTENTE (si existe al arrancar no se graba; durante la grabación se mira cada 2 s y NO se borra). C: < 20 GB libres -> para.
RAM > 1,5 GB -> para. PG: clave SOLO de PGPASSWORD; si falta o falla, sigue en disco y `cargar` sube lo pendiente. Prioridad NORMAL.
Uso: python grabador_vivo.py grabar [minutos=0 (sin fin)] [dir=C:/datos_tslif/vivo] [liq=1] [prof=1]
     python grabador_vivo.py estado [dir]          (por canal y día: mensajes, eventos, huecos, contaminados, tamaños, GB/día y pendientes en PG; sin valores)
     python grabador_vivo.py cargar [dir]          (sube a PG los resúmenes pendientes, ON CONFLICT DO NOTHING)
     python grabador_vivo.py reconstruir DIA [dir] (rehace los resúmenes de un día cerrado desde el crudo: une los minutos PARCIALES de reinicios -> _1m_rec.csv
                                                    y, con PGPASSWORD, sustituye las filas del día en PG)
     python grabador_vivo.py prueba                (SIN red: mensajes sintéticos con el formato oficial; paridad, libro local, reconstrucción y PARAR)"""
import csv, gzip, hashlib, heapq, io, itertools, json, math, os, queue, shutil, sys, tempfile, threading, time, zlib
from datetime import datetime, timezone
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import recursos                                                                           # antes que numpy: 1 hilo BLAS
import numpy as np, pandas as pd
import hl2h_bookticker as H                                                               # CONGELADO: se importa, no se copia ni se toca
from cargar_pg_nuevo import filas_flujo                                                   # la MISMA función del flujo histórico (fut_flujo_1m)

DIR = 'C:/datos_tslif/vivo'; LOGS = os.path.join(DIR, 'logs'); BD = 'btc_cloud'; SIM = 'BTCUSDT'; CANALES = ('bookTicker', 'aggTrade', 'depth')
EVENTO = {'bookTicker': 'bookTicker', 'aggTrade': 'aggTrade', 'depth': 'depthUpdate'}
# Rutas (revisión r339 verificó el aviso de Binance «Important WebSocket Change Notice»: bookTicker en /public, aggTrade en /market; depth es de alta
# frecuencia -> /public). La clásica /ws/ (la del pedido) queda de reserva: el 2026-10-18 conectaba pero no entregaba nada. Ver Conexion.run.
URLS = {'bookTicker': ('wss://fstream.binance.com/public/ws/btcusdt@bookTicker', 'wss://fstream.binance.com/market/ws/btcusdt@bookTicker',
                       'wss://fstream.binance.com/ws/btcusdt@bookTicker'),
        'aggTrade': ('wss://fstream.binance.com/market/ws/btcusdt@aggTrade', 'wss://fstream.binance.com/ws/btcusdt@aggTrade',
                     'wss://fstream.binance.com/public/ws/btcusdt@aggTrade'),
        'depth': ('wss://fstream.binance.com/public/ws/btcusdt@depth@100ms', 'wss://fstream.binance.com/ws/btcusdt@depth@100ms',
                  'wss://fstream.binance.com/market/ws/btcusdt@depth@100ms')}
URL_SNAP, SNAP_NIVELES, SNAP_ESPERA_MIN_MS, SNAP_ESPERA_MAX_MS = 'https://fapi.binance.com/fapi/v1/depth', 1000, 10_000, 300_000    # peso 20 por snapshot
TABLA = {'bookTicker': 'vivo_libro_1m', 'aggTrade': 'vivo_flujo_1m', 'depth': 'vivo_prof_1m'}
MIN_LIBRE_C_GB, RAM_MAX_MB, PARAR_CADA_S = 20, 1500, 2
RECV_TIMEOUT_S, SILENCIO_S, ESPERA_MIN, ESPERA_MAX, ESTABLE_S, FALLOS_ROTAR = 5, 60, 1, 60, 120, 5
GRACIA_MS, GRACIA_PROF_MS, MAX_SALTO_MIN = 2000, 3000, 2 * 1440                          # cierre por reloj: fin del minuto + desfase + gracia
BUF_MAX, PODA = 5000, 0.05                     # depth: eventos en espera de snapshot (≈ 8 min); niveles a > 5 % del medio se podan al cerrar cada minuto
CUB, LIM_CUB = ('t', '1', '5', '10'), (0, 1, 5, 10)                                       # cubetas: en el toque o mejorándolo, <= 1, 5, 10 pb del mejor
CAL = {'bookTicker': ('n_msj', 'n_tardio', 'n_retro', 'n_reinicio', 'n_eventos', 'retraso_med_ms', 'contaminado'),
       'aggTrade': ('n_msj', 'n_tardio', 'n_dup', 'ids_perdidos', 'n_eventos', 'retraso_med_ms', 'contaminado')}
FLUJO = ('n_ops', 'vol_compra', 'vol_venta', 'noc_compra', 'noc_venta', 'p_primero', 'p_ultimo')                     # orden de filas_flujo
CONT_PROF = ('n_ev', 'n_sin_sync', 'n_resync', 'n_snap', 'n_eventos', 'n_tardio', 'n_cruzado')
PROXY = tuple(f'{x}_{l}{c}' for x in ('add', 'ret') for l in 'ba' for c in CUB)
COLS = {'bookTicker': ('simbolo', 't_ms') + tuple(H.COLS_MIN) + CAL['bookTicker'], 'aggTrade': ('simbolo', 't_ms') + FLUJO + CAL['aggTrade'],
        'depth': ('simbolo', 't_ms') + CONT_PROF + PROXY + ('exec_nivel', 'exec_sin_nivel', 'n_desconocido', 'n_trades', 'n_rpi', 'n_sin_nq', 'prof10_b', 'prof10_a',
                                                             'retraso_med_ms', 'contaminado')}
CLAVE_N = {'bookTicker': 'n', 'aggTrade': 'n_ops', 'depth': 'n_ev'}
ENTEROS = {'t_ms', 'n', 'n_ops', 'n_msj', 'n_tardio', 'n_retro', 'n_reinicio', 'n_eventos', 'n_dup', 'ids_perdidos', 'contaminado', 'n_trades', 'n_rpi', 'n_desconocido',
           'n_sin_nq'} | set(CONT_PROF)
SELLO = {k: 'SELLADO (plans/PLAN_GRABADOR_VIVO_PC_NUEVA.md): grabado en vivo por code/cloud/grabador_vivo.py; nadie consulta los valores antes de la '
            'fecha de apertura del plan (solo conteos de integridad).' + (' Familia prospectiva SEPARADA (revisión r339): proxies netos de adicion/retirada '
                                                                            'por nivel; no entra en la Fase 1 historica.' if k == 'depth' else '') for k in CANALES}


def dia(ms): return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime('%Y-%m-%d')
def utc_iso(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def libre_gb(ruta): return shutil.disk_usage(ruta).free / 2 ** 30
def es_nan(x): return isinstance(x, float) and math.isnan(x)


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, f'grabador_{dia(time.time() * 1000)}.log'), 'a', encoding='utf-8') as f: f.write(f'{utc_iso()} {msg}\n')


def ventana_limpia(t_ms, contaminado, W):
    """revisión r339 «exclusión de ventanas contaminadas»: True en el minuto i solo si su ventana [i - W + 1, i] está COMPLETA (un minuto que falta cuenta
    como contaminado) y ningún minuto suyo está contaminado. Para un predictor: W = la ventana causal más larga de sus rasgos (y aparte la de la etiqueta)."""
    ix = pd.to_datetime(np.asarray(t_ms), unit='ms'); s = pd.Series(np.asarray(contaminado, dtype=float), index=ix).asfreq('60s', fill_value=1.0)
    return (s.rolling(W, min_periods=W).sum() == 0).reindex(ix).to_numpy()


# ---------------------------------------------------------------- resumen por minuto: libro al mejor nivel y flujo (misma aritmética que el panel)
def resumir_libro(F, prev, reinicios=()):
    """Un minuto de bookTicker con la aritmética de H.resumir_csv (líneas 66-76; esa función NO se toca). F [k, 4] = bp, bq, ap, aq en orden de llegada
    (TODAS las actualizaciones: las no válidas también encadenan el OFI, como en el CSV); prev = la actualización anterior (NaN = sin anterior);
    reinicios = índices donde el OFI arranca de cero (inicio del día UTC o primera tras una reconexión). Suma con np.add.at como allí (mismo orden)."""
    bp, bq, ap, aq = (np.ascontiguousarray(F[:, j]) for j in range(4)); e = np.empty(len(bp)); rs = set(reinicios); cortes = sorted({0, *rs}) + [len(bp)]
    for i0, i1 in zip(cortes[:-1], cortes[1:]):
        if i1 <= i0: continue
        e[i0:i1] = H.ofi_incrementos(bp[i0:i1], bq[i0:i1], ap[i0:i1], aq[i0:i1], (np.nan,) * 4 if i0 in rs else prev); prev = (bp[i1 - 1], bq[i1 - 1], ap[i1 - 1], aq[i1 - 1])
    ok = (bp < ap) & (bq > 0) & (aq > 0); bp, bq, ap, aq, e = bp[ok], bq[ok], ap[ok], aq[ok], e[ok]
    mid = (bp + ap) / 2; imb = (bq - aq) / (bq + aq); spr = (ap - bp) / mid * 1e4; mic = ((ap * bq + bp * aq) / (bq + aq) - mid) / mid * 1e4
    z = np.zeros(len(bp), dtype=np.intp); acc = {k: np.zeros(1) for k in ('ofi', 'n', 'prof', 'imb', 'spread')}
    np.add.at(acc['ofi'], z, e); np.add.at(acc['n'], z, 1); np.add.at(acc['prof'], z, bq + aq); np.add.at(acc['imb'], z, imb); np.add.at(acc['spread'], z, spr)
    n = np.maximum(acc['n'], 1); c = (lambda x: float(x[-1]) if len(x) else math.nan)
    return {'ofi': float(acc['ofi'][0]), 'n': float(acc['n'][0]), 'prof_media': float((acc['prof'] / n)[0]), 'imb_media': float((acc['imb'] / n)[0]),
            'spread_media': float((acc['spread'] / n)[0]), 'mid_cierre': c(mid), 'imb_cierre': c(imb), 'micro_cierre': c(mic), 'spread_cierre': c(spr)}


class Resumen:
    """Estado del minuto abierto de un canal (minuto de BINANCE = T // 60000). Cierra un minuto al llegar el primer mensaje de un minuto posterior
    (exacto si T no retrocede) o, si no llega nada, por reloj: hora local - desfase (r - E) >= fin del minuto + 2 s."""
    def __init__(self, canal):
        self.canal, self.min, self.desfase, self.pend_ev, self.reiniciar = canal, None, 0, 0, True; self._nuevo()

    def _nuevo(self): self.F, self.reinicios, self.ret = [], [], []; self.c = {k: 0 for k in CAL[self.canal] if k not in ('retraso_med_ms', 'contaminado')}

    def _avanzar(self, m):
        """Cierra los minutos < m (los vacíos también: n = 0 marca ausencia observacional). Devuelve las filas cerradas."""
        if self.min is None: self.min = m; self.c['n_eventos'] += self.pend_ev; self.pend_ev = 0; return []
        if m - self.min > MAX_SALTO_MIN: f = [self.fila()]; self._nuevo(); self.min = m; return f                     # salto absurdo: no se rellenan miles de minutos
        out = []
        while self.min < m: out.append(self.fila()); self._nuevo(); self.min += 1
        return out

    def tic(self, ahora_ms):
        if self.min is None: return []
        lim = (ahora_ms - self.desfase - GRACIA_MS) // 60000
        return self._avanzar(lim) if lim > self.min else []

    def evento(self, ev, r):
        if self.min is None: self.pend_ev += 1
        else: self.c['n_eventos'] += 1
        if ev == 'conectado': self.reiniciar = True

    def cerrar(self): return self._avanzar(self.min + 1) if self.min is not None else []

    def _cal(self): return {**self.c, 'retraso_med_ms': float(np.median(self.ret)) if self.ret else math.nan}


class Libro(Resumen):
    def __init__(self, canal='bookTicker'): super().__init__(canal); self.prev, self.ult_T, self.ult_dia = (np.nan,) * 4, None, None

    def dato(self, d, r):
        T, E = int(d['T']), int(d['E']); x = (float(d['b']), float(d['B']), float(d['a']), float(d['A'])); m = T // 60000
        filas = self._avanzar(m) if self.min is None or m > self.min else []
        if m < self.min: self.c['n_tardio'] += 1; return filas                                                       # su minuto ya se cerró: solo en el crudo
        if self.reiniciar or T // 86_400_000 != self.ult_dia: self.reinicios.append(len(self.F)); self.c['n_reinicio'] += 1; self.reiniciar = False
        if self.ult_T is not None and T < self.ult_T: self.c['n_retro'] += 1
        self.ult_T, self.ult_dia, self.desfase = T, T // 86_400_000, r - E; self.F.append(x); self.ret.append(r - E); self.c['n_msj'] += 1
        return filas

    def fila(self):
        F = np.array(self.F, dtype=np.float64) if self.F else np.empty((0, 4)); res = resumir_libro(F, self.prev, self.reinicios)
        if self.F: self.prev = tuple(F[-1])                                                                       # la cadena sigue en los minutos vacíos
        c = self.c; cont = int(c['n_eventos'] > 0 or c['n_tardio'] > 0 or c['n_retro'] > 0 or res['n'] == 0)
        return {'simbolo': SIM, 't_ms': self.min * 60000, **res, 'n': int(res['n']), **self._cal(), 'contaminado': cont}


class Flujo(Resumen):
    def __init__(self, canal='aggTrade'): super().__init__(canal); self.ult_a, self.vistos, self.acepto = None, set(), False

    def dato(self, d, r):
        T, E, a = int(d['T']), int(d['E']), int(d['a']); m = T // 60000; self.acepto = False
        if a in self.vistos: self.c['n_dup'] += 1; return []                                                          # revisión r339: deduplicación por id agregado
        filas = self._avanzar(m) if self.min is None or m > self.min else []
        self.vistos.add(a); self.acepto = True; x = (T, float(d['q']), float(d['p']), bool(d['m']))
        if self.ult_a is not None and a > self.ult_a + 1: self.c['ids_perdidos'] += a - self.ult_a - 1                # operaciones que no llegaron (huecos)
        self.ult_a = a if self.ult_a is None else max(self.ult_a, a)
        if m < self.min: self.c['n_tardio'] += 1; return filas
        self.desfase = r - E; self.F.append(x); self.ret.append(r - E); self.c['n_msj'] += 1
        return filas

    def fila(self):
        if self.F:
            T, q, p, mk = zip(*self.F); (_, mm, *v), = filas_flujo(pd.DataFrame({'transact_time': T, 'quantity': q, 'price': p, 'is_buyer_maker': mk}))
            assert mm == self.min * 60000
        else: v = [0, 0.0, 0.0, 0.0, 0.0, math.nan, math.nan]
        if len(self.vistos) > 100_000: self.vistos = {x for x in self.vistos if x > self.ult_a - 50_000}
        c = self.c; cont = int(c['n_eventos'] > 0 or c['n_tardio'] > 0 or c['n_dup'] > 0 or c['ids_perdidos'] > 0 or v[0] == 0)
        return {'simbolo': SIM, 't_ms': self.min * 60000, **dict(zip(FLUJO, v)), **self._cal(), 'contaminado': cont}


# ---------------------------------------------------------------- ampliación SELLADA: libro local depth@100ms y proxies netos por nivel
def cubeta(lado, p, bb, ba):
    """Distancia del nivel al MEJOR precio de su lado (libro ANTERIOR al evento), en pb del medio: 't' = en el toque o mejorándolo; luego <= 1, 5, 10 pb."""
    if bb is None or ba is None: return None
    mid = (bb + ba) / 2; dist = ((bb - p) if lado == 'b' else (p - ba)) / mid * 1e4
    for c, lim in zip(CUB, LIM_CUB):
        if dist <= lim: return c
    return None


class Profundidad:
    """Libro local de depth@100ms con el procedimiento OFICIAL de Binance (How to manage a local order book correctly): (1) se acumulan los eventos;
    (2) snapshot REST /fapi/v1/depth?limit=1000; (3) se descartan los u < lastUpdateId; (4) el primero aplicado cumple U <= lastUpdateId <= u (si U >
    lastUpdateId el snapshot es VIEJO: otro); (5) en adelante pu == u del anterior, si no RESINCRONIZACIÓN; (6) cantidades absolutas, 0 = quitar el nivel;
    (7) quitar un nivel que no está es normal. Proxy por minuto y nivel: neto = suma de los cambios de cantidad publicada + lo EJECUTADO allí según aggTrade
    (`nq`, cantidad sin RPI, si existe: lo ejecutado contra RPI no tocó el libro publicado). neto > 0 -> adición neta, < 0 -> retirada neta, en la cubeta del
    nivel en su último cambio del minuto. Binance da cantidades AGREGADAS por nivel: NO se identifican cancelaciones individuales ni vidas < 1 s (revisión r339).
    Cruce por minuto de T: en el borde de un minuto una operación y su cambio de libro pueden caer en minutos distintos (fuga pequeña, declarada).
    RANGO CONOCIDO: el snapshot de 1000 niveles solo cubre ≈ ±10 pb en BTC y la poda (5 %) olvida niveles lejanos; fuera de [piso_b, ∞) y (-∞, techo_a] la
    cantidad previa de un nivel es DESCONOCIDA: su primera actualización no da Δ (n_desconocido, fuera de los proxies) y desde ahí el nivel es conocido."""
    canal = 'depth'

    def __init__(self):
        self.B, self.A, self.bb, self.ba, self.estado, self.ult_u, self.L, self.buf = {}, {}, None, None, 'sin_sync', None, None, []
        self.necesita_snap, self.u_visto, self.ult_dia, self.ult_m, self.acc, self.exe, self.hasta, self.desfase, self.pend_ev = \
            False, None, None, None, {}, {}, None, 0, 0
        self.piso_b, self.techo_a, self.con_b, self.con_a = math.inf, -math.inf, set(), set()

    def _nuevo(self): return {**{k: 0 for k in CONT_PROF}, 'n_desconocido': 0, 'niv': {}, 'ret': []}

    def _acc(self, m):
        if self.hasta is None: self.hasta = m; a = self.acc.setdefault(m, self._nuevo()); a['n_eventos'] += self.pend_ev; self.pend_ev = 0; return a
        return self.acc.setdefault(max(m, self.hasta), self._nuevo())                                                # tardío: cuenta en el minuto abierto

    def _mejor(self): self.bb = max(self.B) if self.B else None; self.ba = min(self.A) if self.A else None

    def _desync(self):
        self.B, self.A, self.bb, self.ba, self.estado, self.ult_u, self.buf = {}, {}, None, None, 'sin_sync', None, []
        self.piso_b, self.techo_a, self.con_b, self.con_a = math.inf, -math.inf, set(), set()                         # nada conocido

    def _prof10(self):
        if self.bb is None or self.ba is None: return (math.nan, math.nan)
        mid = (self.bb + self.ba) / 2
        return (float(sum(q for p, q in self.B.items() if p >= mid * (1 - 1e-3))), float(sum(q for p, q in self.A.items() if p <= mid * (1 + 1e-3))))

    def evento(self, ev, r):
        if self.hasta is None: self.pend_ev += 1
        else: self._acc((r - self.desfase) // 60000)['n_eventos'] += 1
        if ev == 'conectado': self._desync(); self.necesita_snap = False                                              # paso 1: se acumula y luego snapshot

    def previo(self, d):
        """Punto de control al empezar el día UTC (estado ANTERIOR al primer evento del día): cada día se reconstruye desde su propio crudo."""
        dd = int(d['T']) // 86_400_000; cp = None
        if self.estado == 'sync' and self.ult_dia is not None and dd > self.ult_dia:
            cp = {'u': self.ult_u, 'b': [[p, q] for p, q in self.B.items()], 'a': [[p, q] for p, q in self.A.items()], 'con_b': sorted(self.con_b),
                  'con_a': sorted(self.con_a), 'piso_b': None if self.piso_b == -math.inf else self.piso_b, 'techo_a': None if self.techo_a == math.inf else self.techo_a}
        self.ult_dia = dd if self.ult_dia is None else max(self.ult_dia, dd); return cp

    def dato(self, d, r):
        T = int(d['T']); self.desfase = r - int(d['E']); self.u_visto = int(d['u']); a = self._acc(T // 60000)
        if self.estado == 'sync': self._en_sync(d, r)
        elif self.estado == 'alineando': self._alinear(d, r)
        else: self.buf.append((d, r)); del self.buf[:-BUF_MAX]; self.necesita_snap = True; a['n_sin_sync'] += 1
        return []

    def _en_sync(self, d, r, contar=True):
        u, pu = int(d['u']), int(d['pu'])
        if u <= self.ult_u: return                                                                                    # ya incluido (repetido o anterior al control)
        if pu != self.ult_u:                                                                                          # paso 5: discontinuidad -> resincronizar
            a = self._acc(int(d['T']) // 60000); a['n_resync'] += 1; a['n_sin_sync'] += contar; self._desync(); self.buf = [(d, r)]; self.necesita_snap = True; return
        self._aplicar(d, r); self.ult_u = u

    def _alinear(self, d, r, contar=True):
        U, u = int(d['U']), int(d['u']); a = self._acc(int(d['T']) // 60000)
        if u < self.L: a['n_sin_sync'] += contar; return                                                              # paso 3
        if U <= self.L: self.estado = 'sync'; self._aplicar(d, r); self.ult_u = u; return                             # paso 4
        a['n_sin_sync'] += contar; self.estado = 'sin_sync'; self.buf.append((d, r)); self.necesita_snap = True        # snapshot VIEJO: otro

    def _reprocesar(self, buf):
        for d, r in buf:
            if self.estado == 'alineando': self._alinear(d, r, contar=False)
            elif self.estado == 'sync': self._en_sync(d, r, contar=False)
            else: self.buf.append((d, r))

    def snapshot(self, o, r):
        buf, L = self.buf, int(o['lastUpdateId']); self._desync()
        self.B = {float(p): float(q) for p, q in o['bids'] if float(q) > 0}; self.A = {float(p): float(q) for p, q in o['asks'] if float(q) > 0}
        self.piso_b = -math.inf if len(o['bids']) < SNAP_NIVELES or not self.B else min(self.B)                       # < 1000 niveles = el libro entero
        self.techo_a = math.inf if len(o['asks']) < SNAP_NIVELES or not self.A else max(self.A)
        self.L, self.estado, self.necesita_snap = L, 'alineando', False; self._mejor(); self._acc((r - self.desfase) // 60000)['n_snap'] += 1; self._reprocesar(buf)

    def cargar_libro(self, o, r):
        """Punto de control del crudo (solo al reconstruir): si ya hay libro sincronizado no hace falta."""
        if self.estado == 'sync': return
        buf = self.buf; self._desync(); self.B = {float(p): float(q) for p, q in o['b']}; self.A = {float(p): float(q) for p, q in o['a']}
        self.con_b, self.con_a = set(map(float, o['con_b'])), set(map(float, o['con_a']))
        self.piso_b = -math.inf if o['piso_b'] is None else float(o['piso_b']); self.techo_a = math.inf if o['techo_a'] is None else float(o['techo_a'])
        self.ult_u, self.estado, self.necesita_snap = int(o['u']), 'sync', False; self._mejor(); self._reprocesar(buf)

    def _aplicar(self, d, r):
        T = int(d['T']); m = T // 60000; tard = self.hasta is not None and m < self.hasta; a = self._acc(m)
        if tard: a['n_tardio'] += 1
        if self.ult_m is not None and m > self.ult_m and self.ult_m in self.acc: self.acc[self.ult_m]['prof10'] = self._prof10()   # final del minuto anterior
        bb, ba = self.bb, self.ba; nuevos = {'b': [], 'a': []}
        for lado, nivs, L, con in (('b', d['b'], self.B, self.con_b), ('a', d['a'], self.A, self.con_a)):
            for ps, qs in nivs:
                p, q = float(ps), float(qs); dq = q - L.get(p, 0.0)
                if q > 0: L[p] = q; nuevos[lado].append(p)
                else: L.pop(p, None)
                if not ((p >= self.piso_b) if lado == 'b' else (p <= self.techo_a)) and p not in con:                  # cantidad previa desconocida
                    con.add(p); a['n_desconocido'] += 1; continue
                if not tard: x = a['niv'].setdefault((lado, p), [0.0, None]); x[0] += dq; x[1] = cubeta(lado, p, bb, ba)
        # mejor precio incremental: solo se recorre el libro si desapareció el mejor anterior
        self.bb = (max(self.B) if self.B else None) if bb is None or bb not in self.B else max([bb] + nuevos['b'])
        self.ba = (min(self.A) if self.A else None) if ba is None or ba not in self.A else min([ba] + nuevos['a'])
        a['n_ev'] += 1; a['ret'].append(r - int(d['E'])); self.ult_m = m if self.ult_m is None else max(self.ult_m, m)
        if self.bb is not None and self.ba is not None and self.bb >= self.ba: a['n_cruzado'] += 1

    def trade(self, d):
        """Operación ya deduplicada por Flujo: lado del libro consumido (m = true: el comprador es el creador -> se ejecutó contra la COMPRA)."""
        T = int(d['T']); m = T // 60000; q = float(d['q']); nq = float(d['nq']) if 'nq' in d else q
        if self.hasta is not None and m < self.hasta: self._acc(m)['n_tardio'] += 1; return
        e = self.exe.setdefault(m, {'q': {}, 'n': 0, 'rpi': 0, 'sin_nq': 0}); k = ('b' if d['m'] else 'a', float(d['p']))
        e['q'][k] = e['q'].get(k, 0.0) + nq; e['n'] += 1; e['rpi'] += int(nq < q); e['sin_nq'] += int('nq' not in d)

    def _fila(self, m):
        a = self.acc.pop(m, None) or self._nuevo(); e = self.exe.pop(m, None) or {'q': {}, 'n': 0, 'rpi': 0, 'sin_nq': 0}
        for k in [k for k in self.exe if k < m]: del self.exe[k]
        tot = {k: 0.0 for k in PROXY}; ex_niv = 0.0
        for (lado, p), (sd, cub) in a['niv'].items():
            x = e['q'].pop((lado, p), 0.0); ex_niv += x; neto = sd + x
            if cub is None: continue
            if neto > 0: tot[f'add_{lado}{cub}'] += neto
            elif neto < 0: tot[f'ret_{lado}{cub}'] -= neto
        pb, pa = a['prof10'] if 'prof10' in a else (self._prof10() if self.estado == 'sync' and m == self.ult_m else (math.nan, math.nan))
        cont = int(any(a[k] for k in CONT_PROF if k != 'n_ev') or a['n_ev'] == 0)
        return {'simbolo': SIM, 't_ms': m * 60000, **{k: a[k] for k in CONT_PROF}, **tot, 'exec_nivel': ex_niv, 'exec_sin_nivel': float(sum(e['q'].values())),
                'n_desconocido': a['n_desconocido'], 'n_trades': e['n'], 'n_rpi': e['rpi'], 'n_sin_nq': e['sin_nq'], 'prof10_b': pb, 'prof10_a': pa,
                'retraso_med_ms': float(np.median(a['ret'])) if a['ret'] else math.nan, 'contaminado': cont}

    def _cerrar_hasta(self, lim):
        out = []
        if lim - self.hasta > MAX_SALTO_MIN: out.append(self._fila(self.hasta)); self.hasta = lim; return out
        while self.hasta < lim: out.append(self._fila(self.hasta)); self.hasta += 1
        if out and self.estado == 'sync' and self.bb is not None and self.ba is not None:                            # poda determinista (también al reconstruir)
            mid = (self.bb + self.ba) / 2; tb, ta = mid * (1 - PODA), mid * (1 + PODA)
            for p in [p for p in self.B if p < tb]: del self.B[p]
            for p in [p for p in self.A if p > ta]: del self.A[p]
            self.piso_b, self.techo_a = max(self.piso_b, tb), min(self.techo_a, ta)                                   # lo podado vuelve a ser desconocido
            self.con_b, self.con_a = {p for p in self.con_b if p >= tb}, {p for p in self.con_a if p <= ta}
        return out

    def tic(self, ahora_ms):
        if self.hasta is None: return []
        lim = (ahora_ms - self.desfase - GRACIA_PROF_MS) // 60000
        return self._cerrar_hasta(lim) if lim > self.hasta else []

    def cerrar(self): return self._cerrar_hasta(max([self.hasta] + list(self.acc)) + 1) if self.hasta is not None else []


# ---------------------------------------------------------------- disco y PostgreSQL
def ddl():
    tipo = lambda c: 'varchar NOT NULL' if c == 'simbolo' else 'bigint NOT NULL' if c == 't_ms' else 'bigint' if c == 'ids_perdidos' else \
        'integer' if c in ENTEROS else 'real' if c == 'retraso_med_ms' else 'double precision'
    out = []
    for k in CANALES:
        out.append(f"CREATE TABLE IF NOT EXISTS {BD}.{TABLA[k]} ({', '.join(f'{c} {tipo(c)}' for c in COLS[k])}, PRIMARY KEY (simbolo, t_ms))")
        out.append(f"COMMENT ON TABLE {BD}.{TABLA[k]} IS '{SELLO[k]}'")
    return out


def tupla_pg(canal, f): return tuple(None if es_nan(f[c]) else f[c] for c in COLS[canal])
def sql_insert(canal): return f"INSERT INTO {BD}.{TABLA[canal]} ({', '.join(COLS[canal])}) VALUES %s ON CONFLICT (simbolo, t_ms) DO NOTHING"


def conectar_pg():
    import psycopg2
    return psycopg2.connect(host='127.0.0.1', port=5432, user='root', password=os.environ['PGPASSWORD'], dbname=BD, connect_timeout=5,
                            options='-c statement_timeout=10000')


class PG:
    """Escritura en btc_cloud de lo resumido. Clave SOLO de PGPASSWORD (nunca en el código). Si falta o falla, el resumen queda en el CSV y `cargar` lo sube.
    Tras un fallo reintenta a los 10 min. No se registra el texto del error (solo su tipo)."""
    def __init__(self): self.cn, self.reintento = None, 0.0

    def abrir(self):
        if self.cn is not None: return True
        if not os.environ.get('PGPASSWORD') or time.time() < self.reintento or libre_gb('C:/') < MIN_LIBRE_C_GB: return False
        try:
            self.cn = conectar_pg(); cur = self.cn.cursor(); [cur.execute(x) for x in ddl()]; self.cn.commit(); log('PG abierta (btc_cloud)'); return True
        except Exception as e: self._fallo(e); return False

    def _fallo(self, e):
        log(f'PG no disponible ({type(e).__name__}); el resumen queda en el CSV y `cargar` lo sube'); self.reintento = time.time() + 600
        try: self.cn is not None and self.cn.close()
        except Exception: pass
        self.cn = None

    def subir(self, canal, filas):
        if not filas or not self.abrir(): return 0
        try:
            from psycopg2.extras import execute_values
            cur = self.cn.cursor(); execute_values(cur, sql_insert(canal), [tupla_pg(canal, f) for f in filas]); self.cn.commit(); return len(filas)
        except Exception as e: self._fallo(e); return 0


def escribir_gz(f, lineas):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, 'ab') as h: h.write(gzip.compress(('\n'.join(lineas) + '\n').encode('utf-8'), compresslevel=6))    # un miembro (anexable)


def leer_csv(f):
    """Celdas vacías (NaN) -> NaN; enteros como int."""
    conv = lambda k, v: v if k == 'simbolo' else (int(v) if v != '' else None) if k in ENTEROS else (float(v) if v != '' else math.nan)
    with open(f, newline='', encoding='utf-8') as h: return [{k: conv(k, v) for k, v in r.items()} for r in csv.DictReader(h)]


def pedir_snapshot():
    import requests
    r = requests.get(URL_SNAP, params={'symbol': SIM, 'limit': SNAP_NIVELES}, timeout=5); r.raise_for_status(); return r.text


class Procesador:
    """El ÚNICO hilo de cálculo: parsea, escribe el crudo (un miembro gzip por minuto de recepción y canal), cierra los minutos del resumen y, para depth,
    pide el snapshot REST (bloquea ≤ 5 s; la cola amortigua). crudo=False / sufijo / rango: modo RECONSTRUCCIÓN (relee el crudo, no escribe crudo)."""
    def __init__(self, d, db=None, canales=CANALES, pedir_snap=None, crudo=True, sufijo='_1m', rango=None):
        self.d, self.db, self.pedir_snap, self.crudo_on, self.sufijo, self.rango = d, db, pedir_snap, crudo, sufijo, rango
        self.res = {k: {'bookTicker': Libro, 'aggTrade': Flujo, 'depth': Profundidad}[k]() for k in canales}
        self.crudo = {k: [None, []] for k in canales}; self.cuenta = {k: {'m': 0, 'c': 0, 'ev': 0, 'snap': 0, 'malos': 0} for k in canales}
        self.prox_snap, self.espera_snap = 0, SNAP_ESPERA_MIN_MS

    def procesar(self, it):
        canal, r, tipo, x = it; self.tic(r); R = self.res[canal]; n = self.cuenta[canal]
        if tipo == 'ev':
            self._linea(canal, r, json.dumps({'r': r, 'ev': x[0], **({'info': x[1]} if x[1] else {})}, separators=(',', ':'))); R.evento(x[0], r); n['ev'] += 1; return
        if tipo == 'snap':                                                                                              # x = (texto, r_fin)
            self._linea(canal, r, '{"r":%d,"snap":%s,"r_fin":%d}' % (r, x[0], x[1])); n['snap'] += 1; R.snapshot(json.loads(x[0]), r); return
        if tipo == 'libro': R.cargar_libro(x, r); return                                                               # solo al reconstruir
        try: d = json.loads(x)
        except (ValueError, TypeError): d = None
        if not (isinstance(d, dict) and d.get('e') == EVENTO[canal] and d.get('s') == SIM and '\n' not in x):
            self._linea(canal, r, json.dumps({'r': r, 'c': x}, separators=(',', ':'))); n['c'] += 1; return
        try:
            cp = R.previo(d) if canal == 'depth' else None
            if cp is not None: self._linea(canal, r, json.dumps({'r': r, 'libro': cp}, separators=(',', ':')))
            self._linea(canal, r, '{"r":%d,"m":%s}' % (r, x)); n['m'] += 1                                              # el mensaje TAL CUAL (sin re-serializar)
            self._emitir(canal, R.dato(d, r))
            if canal == 'aggTrade' and R.acepto and 'depth' in self.res: self.res['depth'].trade(d)
        except (KeyError, ValueError, TypeError) as e:
            n['malos'] += 1
            if n['malos'] <= 5: log(f'{canal}: mensaje con campos inesperados ({type(e).__name__}); queda en el crudo')
        if canal == 'depth' and R.necesita_snap and self.pedir_snap is not None and r >= self.prox_snap: self._snap(r)

    def _snap(self, r):
        """Paso 2 de Binance. Se sella con la r del evento que lo pidió (crudo ordenado) y r_fin = fin real de la petición. Espera >= 10 s entre snapshots."""
        try:
            txt = self.pedir_snap(); o = json.loads(txt); assert 'lastUpdateId' in o and 'bids' in o and 'asks' in o
            if '\n' in txt: txt = json.dumps(o, separators=(',', ':'))
        except Exception as e:
            self.prox_snap = r + self.espera_snap; self.espera_snap = min(SNAP_ESPERA_MAX_MS, 2 * self.espera_snap)
            self.procesar(('depth', r, 'ev', ('error_snapshot', type(e).__name__))); return
        self.prox_snap, self.espera_snap = r + SNAP_ESPERA_MIN_MS, SNAP_ESPERA_MIN_MS; self.procesar(('depth', r, 'snap', (txt, int(time.time() * 1000))))

    def _linea(self, canal, r, s):
        if not self.crudo_on: return
        b = self.crudo[canal]; mm = r // 60000
        if b[1] and mm != b[0]: self._volcar(canal)
        b[0] = mm; b[1].append(s)

    def _volcar(self, canal):
        b = self.crudo[canal]
        if b[1]: escribir_gz(os.path.join(self.d, canal, f'{dia(b[0] * 60000)}.jsonl.gz'), b[1])
        b[0], b[1] = None, []

    def _emitir(self, canal, filas):
        if self.rango: filas = [f for f in filas if self.rango[0] <= f['t_ms'] < self.rango[1]]
        for f in filas:
            fc = os.path.join(self.d, canal, f"{dia(f['t_ms'])}{self.sufijo}.csv"); nuevo = not os.path.exists(fc); os.makedirs(os.path.dirname(fc), exist_ok=True)
            with open(fc, 'a', newline='', encoding='utf-8') as h:
                w = csv.DictWriter(h, fieldnames=COLS[canal]); nuevo and w.writeheader(); w.writerow({k: ('' if es_nan(v) else v) for k, v in f.items()})
        if filas and self.db is not None: self.db.subir(canal, filas)

    def tic(self, ahora_ms):
        for k, R in self.res.items():
            self._emitir(k, R.tic(ahora_ms))
            if self.crudo[k][1] and (ahora_ms - 1500) // 60000 > self.crudo[k][0]: self._volcar(k)                    # margen: el reloj de otro canal va unos ms por delante

    def cerrar(self):
        for k, R in self.res.items(): self._emitir(k, R.cerrar()); self._volcar(k)


# ---------------------------------------------------------------- E/S: un hilo por WebSocket
class Reloj:
    ahora = staticmethod(time.time)
    @staticmethod
    def esperar(ev, s): ev.wait(s)


class Conexion(threading.Thread):
    """Hilo de E/S (sin cálculo): recibe, sella la hora local de recepción y encola; los eventos de conexión también se encolan (van al crudo).
    Espera exponencial 1 -> 60 s, que vuelve a 1 tras una conexión de > 120 s. Ruta: una URL que nunca dio datos se cambia por la siguiente tras su primer
    intento fallido; una que sí dio, tras 5 intentos seguidos sin datos (si Binance la retira). `ws` = módulo websocket-client (o un falso en `prueba`)."""
    def __init__(self, canal, urls, cola, parar, ws, reloj=Reloj):
        super().__init__(daemon=True, name=f'ws-{canal}'); self.canal, self.urls, self.cola, self.parar, self.ws, self.reloj = canal, urls, cola, parar, ws, reloj
        self.n, self.iu, self.fallos, self.buenas, self.marca = 0, 0, 0, set(), EVENTO[canal]

    def _ev(self, ev, info=''): self.cola.put((self.canal, int(self.reloj.ahora() * 1000), 'ev', (ev, str(info)[:300])))

    def run(self):
        espera = ESPERA_MIN
        while not self.parar.is_set():
            ws, t_con, datos, iu = None, None, 0, self.iu % len(self.urls)
            try:
                ws = self.ws.create_connection(self.urls[iu], timeout=RECV_TIMEOUT_S); t_con = ult = self.reloj.ahora(); self._ev('conectado', self.urls[iu])
                while not self.parar.is_set():
                    try: m = ws.recv()
                    except self.ws.WebSocketTimeoutException:
                        if self.reloj.ahora() - ult >= SILENCIO_S: self._ev('silencio_60s', f'{datos} datos en esta conexion'); break
                        continue
                    if not m: self._ev('cerrado', 'mensaje vacio'); break
                    self.cola.put((self.canal, int(self.reloj.ahora() * 1000), 'm', m))
                    if self.marca in m: datos += 1; self.n += 1; ult = self.reloj.ahora()                           # dato = trae el tipo de evento (sin parsear)
            except self.ws.WebSocketConnectionClosedException as e: self._ev('cerrado', f'{type(e).__name__}: {e}')
            except Exception as e: self._ev('error', f'{type(e).__name__}: {e}')
            finally:
                try: ws is not None and ws.close()
                except Exception: pass
            if self.parar.is_set(): break
            if datos: self.buenas.add(iu); self.fallos = 0
            else:
                self.fallos += 1
                if iu not in self.buenas or self.fallos >= FALLOS_ROTAR: self.iu += 1; self.fallos = 0
            if t_con is not None and self.reloj.ahora() - t_con > ESTABLE_S: espera = ESPERA_MIN
            self._ev('reconexion', f'espera {espera} s; url {self.iu % len(self.urls)}'); self.reloj.esperar(self.parar, espera); espera = min(ESPERA_MAX, espera * 2)
        self._ev('parada')


def lanzar_liq(d):
    """(c) Liquidaciones: se REUTILIZA l2v_grabador.Liquidaciones tal cual (Binance !forceOrder@arr por /market/ws/, instantánea de 1 orden por símbolo y
    segundo, y Bybit allLiquidation.BTCUSDT): 2 hilos más de E/S sin cálculo -> <d>/liq/<exchange>/<dia>.jsonl.gz."""
    import l2v_grabador as L
    L.LOGS = LOGS; L.PARAR_LIQ.clear(); hs = [L.Liquidaciones(n, u, s, lat, os.path.join(d, 'liq')) for n, (u, s, lat) in L.LIQ.items()]
    for h in hs: h.start()
    return hs


def parar_liq(hs):
    if not hs: return
    import l2v_grabador as L
    L.PARAR_LIQ.set()
    for h in hs: h.join(timeout=70)
    if any(h.is_alive() for h in hs): log('liquidaciones: algún hilo no terminó en 70 s (su último tramo puede perderse)')


def cerrojo(d):
    import psutil
    f = os.path.join(d, 'grabador.pid')
    if os.path.exists(f):
        try:
            p = psutil.Process(int(open(f).read().strip()))
            if p.is_running() and p.pid != os.getpid() and any('grabador_vivo.py' in x for x in p.cmdline()): return False
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError): pass
    open(f, 'w').write(str(os.getpid())); return True


def cerrar_dia(d, dd):
    """Manifiesto de integridad del día cerrado (a las 00:05 UTC del siguiente): tamaño y sha256 de cada archivo."""
    fs = [(k, os.path.join(d, k, dd + s)) for k in CANALES for s in ('.jsonl.gz', '_1m.csv')]
    dl = os.path.join(d, 'liq'); fs += [(f'liq_{x}', os.path.join(dl, x, dd + '.jsonl.gz')) for x in (sorted(os.listdir(dl)) if os.path.isdir(dl) else [])]
    with open(os.path.join(d, 'manifiesto.csv'), 'a', encoding='utf-8') as h:
        for k, f in fs:
            if not os.path.exists(f): continue
            s = hashlib.sha256()
            with open(f, 'rb') as g:
                for b in iter(lambda: g.read(1 << 22), b''): s.update(b)
            h.write(f'{dd},{k},{os.path.basename(f)},{os.path.getsize(f)},{s.hexdigest()},{utc_iso()}\n')


def grabar(minutos=0, d=DIR, liq=True, prof=True, ws=None, urls=None, _seg=0):
    """Bucle del hilo de cálculo. ws/urls/_seg solo para `prueba` (WebSocket falso, sin PG, sin liquidaciones ni depth)."""
    global LOGS
    os.makedirs(d, exist_ok=True); LOGS = os.path.join(d, 'logs'); prueba = ws is not None; fparar = os.path.join(d, 'PARAR')
    if os.path.exists(fparar): print('PARAR presente: no se graba (borrarlo para reanudar)'); log('PARAR presente al arrancar: no se graba'); return   # revisión r339
    if ws is None:
        try: import websocket as ws
        except ImportError: print('falta websocket-client (pip install websocket-client): no se graba'); log('falta websocket-client: no se graba'); sys.exit(2)
    if not cerrojo(d): print('ya hay un grabador vivo; salgo'); return
    if libre_gb(d) < MIN_LIBRE_C_GB: log(f'ALERTA_DISCO_C libre {libre_gb(d):.1f} GB < {MIN_LIBRE_C_GB}: no se graba'); sys.exit(3)
    import psutil
    try: psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS if os.name == 'nt' else 0)
    except Exception: pass
    canales = tuple(k for k in CANALES if prof or k != 'depth'); db = None if prueba else PG(); urls = urls or URLS; cola = queue.Queue(); parar = threading.Event()
    P = Procesador(d, db, canales, pedir_snap=None if prueba else pedir_snapshot)
    hilos = [Conexion(k, urls[k], cola, parar, ws) for k in canales]; hl = lanzar_liq(d) if liq and not prueba else []
    log(f'INICIO pid {os.getpid()} canales {canales} liq {"si" if hl else "no"} PG {"si" if db is not None and db.abrir() else "no"} dir {d}')
    for h in hilos: h.start()
    t0 = time.time(); t_fin = t0 + (_seg or 60 * minutos) if (_seg or minutos) else None; m_act, h_act, t_par = int(t0 // 60), int(t0 // 3600), t0
    dmanif = dia((t0 - 300) * 1000); motivo, codigo = 'fin', 0
    try:
        while True:
            try: it = cola.get(timeout=0.5)
            except queue.Empty: it = None
            if it is not None: P.procesar(it)
            else: P.tic(int(time.time() * 1000))
            ahora = time.time()
            if t_fin and ahora >= t_fin: motivo = 'minutos pedidos cumplidos'; break
            if ahora - t_par >= PARAR_CADA_S:
                t_par = ahora
                if os.path.exists(fparar): motivo = 'fichero PARAR (se conserva: borrarlo para reanudar)'; break
            if int(ahora // 60) == m_act: continue
            m_act = int(ahora // 60)                                                                              # tareas de cada minuto
            if libre_gb(d) < MIN_LIBRE_C_GB: motivo, codigo = f'ALERTA_DISCO_C libre {libre_gb(d):.1f} GB < {MIN_LIBRE_C_GB}', 3; break
            if not all(h.is_alive() for h in hilos): motivo, codigo = 'un hilo de E/S murio', 5; break
            if dia((ahora - 300) * 1000) != dmanif: cerrar_dia(d, dmanif); dmanif = dia((ahora - 300) * 1000)
            if int(ahora // 3600) != h_act:
                h_act = int(ahora // 3600); ram = recursos.ram_mb()
                log('HORA ' + ' '.join(f'{h.canal} datos {h.n} url {h.iu % len(h.urls)} | crudo {P.cuenta[h.canal]}' for h in hilos)
                    + ''.join(f' liq_{h.nombre} datos {h.n}{"" if h.is_alive() else " MUERTO"}' for h in hl)
                    + f' cola {cola.qsize()} RAM {ram:.0f} MB libre C {libre_gb(d):.1f} GB PG {"si" if db is not None and db.cn is not None else "no"}')
                if ram > RAM_MAX_MB: motivo, codigo = f'ALERTA_RAM {ram:.0f} MB > {RAM_MAX_MB}', 4; break
    except KeyboardInterrupt: motivo = 'Ctrl+C'
    finally:
        parar.set()
        for h in hilos: h.join(timeout=RECV_TIMEOUT_S + 5)
        while True:
            try: P.procesar(cola.get_nowait())
            except queue.Empty: break
        P.cerrar(); parar_liq(hl); log(f'FIN ({motivo}) crudo {P.cuenta}')
    if codigo: sys.exit(codigo)


# ---------------------------------------------------------------- estado, carga y reconstrucción
def leer_crudo(f):
    """Cuenta líneas por tipo SIN mirar valores; un último miembro TRUNCADO (muerte durante el anexado) se señala y se cuentan las líneas anteriores."""
    n, ev, trunc = {'m': 0, 'c': 0, 'snap': 0, 'libro': 0}, {}, ''
    try:
        for l in gzip.open(f, 'rt', encoding='utf-8'):
            x = json.loads(l); k = next((k for k in n if k in x), None)
            if k: n[k] += 1
            else: ev[x['ev']] = ev.get(x['ev'], 0) + 1
    except (EOFError, gzip.BadGzipFile, OSError, ValueError, zlib.error) as e: trunc = f'TRUNCADO ({type(e).__name__})'
    return n, ev, trunc


def estado(d=DIR, pg=True):
    """Integridad por canal y día, sin valores: líneas por tipo, eventos, minutos, vacíos (ausencia observacional), huecos (minutos que faltan), duplicados,
    contaminados, tardíos, reinicios, ids perdidos y repetidos, resincronizaciones, MB, GB/día estimado y filas pendientes de subir a PG."""
    cn = None
    if pg and os.environ.get('PGPASSWORD'):
        try: cn = conectar_pg()
        except Exception as e: print('PG no disponible:', type(e).__name__)
    for k in CANALES:
        dk = os.path.join(d, k); dias = sorted({x[:10] for x in os.listdir(dk)}) if os.path.isdir(dk) else []; tot_b, tot_m = 0, 0
        for dd in dias:
            gz, fc = os.path.join(dk, dd + '.jsonl.gz'), os.path.join(dk, dd + '_1m.csv'); n, ev, tr = leer_crudo(gz) if os.path.exists(gz) else ({}, {}, 'sin crudo')
            r = leer_csv(fc) if os.path.exists(fc) else []; t = sorted({x['t_ms'] for x in r}); s = lambda c: sum(x.get(c) or 0 for x in r)
            hue = int(sum(np.diff(t) // 60000 - 1)) if len(t) > 1 else 0; pend = ''
            if cn is not None:
                cur = cn.cursor(); t0 = int(pd.Timestamp(dd, tz='UTC').value // 10 ** 6)
                cur.execute(f'SELECT count(*) FROM {BD}.{TABLA[k]} WHERE t_ms >= %s AND t_ms < %s', (t0, t0 + 86_400_000)); pend = f' pendientes_PG {len(t) - cur.fetchone()[0]}'
            b = os.path.getsize(gz) if os.path.exists(gz) else 0; tot_b += b; tot_m += len(t)
            extra = f"resync {s('n_resync')} snaps {s('n_snap')} sin_sync {s('n_sin_sync')}" if k == 'depth' else \
                f"tardios {s('n_tardio')} reinicios {s('n_reinicio')} ids_perdidos {s('ids_perdidos')} repetidos {s('n_dup')}"
            print(k, dd, 'lineas', n, 'eventos', ev, 'minutos', len(t), 'vacios', sum(1 for x in r if x[CLAVE_N[k]] == 0), 'huecos', hue, 'duplicados', len(r) - len(t),
                  'contaminados', s('contaminado'), extra, f'MB {(b + (os.path.getsize(fc) if os.path.exists(fc) else 0)) / 2 ** 20:.2f}',
                  ('reconstruido' if os.path.exists(os.path.join(dk, dd + '_1m_rec.csv')) else '') + tr + pend)
        if tot_m: print(k, f'GB/dia estimado (crudo, con {tot_m} minutos): {tot_b / tot_m * 1440 / 2 ** 30:.3f}')
    if cn is not None: cn.close()
    if os.path.isdir(os.path.join(d, 'liq')):
        import l2v_grabador as L; L.estado_liq(os.path.join(d, 'liq'))


def cargar(d=DIR):
    """Sube a PG los resúmenes de los CSV (ON CONFLICT DO NOTHING: solo entran los pendientes). Imprime conteos, no valores."""
    assert os.environ.get('PGPASSWORD'), 'falta PGPASSWORD'
    from psycopg2.extras import execute_values
    cn = conectar_pg(); cur = cn.cursor(); [cur.execute(x) for x in ddl()]; cn.commit()
    for k in CANALES:
        cur.execute(f'SELECT count(*) FROM {BD}.{TABLA[k]}'); a = cur.fetchone()[0]; dk = os.path.join(d, k)
        for f in sorted(x for x in os.listdir(dk) if x.endswith('_1m.csv')) if os.path.isdir(dk) else []:
            execute_values(cur, sql_insert(k), [tupla_pg(k, x) for x in leer_csv(os.path.join(dk, f))], page_size=2000); cn.commit()
        cur.execute(f'SELECT count(*) FROM {BD}.{TABLA[k]}'); print(TABLA[k], 'filas nuevas', cur.fetchone()[0] - a)
    cn.close()


def items_crudo(f, canal, desde=None, hasta=None):
    """Relee un crudo como la cola del grabador: el mensaje se RECORTA del texto (tal cual, sin re-serializar); eventos, snapshots y puntos de control.
    Un último miembro truncado corta la lectura ahí."""
    if not os.path.exists(f): return
    try:
        for l in gzip.open(f, 'rt', encoding='utf-8'):
            j = l.index(','); r = int(l[5:j])
            if desde is not None and r < desde: continue
            if hasta is not None and r >= hasta:
                if r >= hasta + 60_000: break
                continue
            if l[j + 1:j + 5] == '"m":': yield (canal, r, 'm', l.rstrip('\n')[j + 5:-1]); continue
            o = json.loads(l)
            if 'ev' in o: yield (canal, r, 'ev', (o['ev'], o.get('info', '')))
            elif 'c' in o: yield (canal, r, 'm', o['c'])
            elif 'snap' in o: yield (canal, r, 'snap', (json.dumps(o['snap'], separators=(',', ':')), o['r_fin']))
            elif 'libro' in o: yield (canal, r, 'libro', o['libro'])
    except (EOFError, gzip.BadGzipFile, OSError, zlib.error): return


def reconstruir(dd, d=DIR, pg=True, cola_min=5):
    """revisión r339 «reconstrucción de minutos parciales»: rehace los resúmenes del día dd desde el crudo de TODAS sus conexiones y procesos, fusionados por
    hora de recepción (cada canal en su orden). Un reinicio del proceso a mitad de minuto deja dos filas parciales en el CSV en vivo; aquí sale UNA.
    Lee también la cola del día anterior y la cabeza del siguiente (cola_min minutos: mensajes del borde que llegaron al otro lado de las 00:00 locales).
    El libro local de depth se recupera con los snapshots y el punto de control del crudo (sin red). Salida: <canal>/<dd>_1m_rec.csv y, con PGPASSWORD,
    sustituye las filas del día en PG en una transacción. Imprime conteos, no valores."""
    t0 = int(pd.Timestamp(dd, tz='UTC').value // 10 ** 6); t1 = t0 + 86_400_000; cm = cola_min * 60_000
    canales = tuple(k for k in CANALES if os.path.exists(os.path.join(d, k, f'{dd}.jsonl.gz')))
    for k in canales:
        f = os.path.join(d, k, f'{dd}_1m_rec.csv')
        if os.path.exists(f): os.remove(f)
    seqs = [itertools.chain(items_crudo(os.path.join(d, k, f'{dia(t0 - 1)}.jsonl.gz'), k, desde=t0 - cm) if cm else iter(()),
                            items_crudo(os.path.join(d, k, f'{dd}.jsonl.gz'), k), items_crudo(os.path.join(d, k, f'{dia(t1)}.jsonl.gz'), k, hasta=t1 + cm)) for k in canales]
    P = Procesador(d, None, canales, pedir_snap=None, crudo=False, sufijo='_1m_rec', rango=(t0, t1))
    for it in heapq.merge(*seqs, key=lambda x: x[1]): P.procesar(it)
    P.cerrar(); res = {}
    for k in canales:
        f = os.path.join(d, k, f'{dd}_1m_rec.csv'); r = leer_csv(f) if os.path.exists(f) else []; res[k] = r
        print('reconstruido', k, dd, 'minutos', len(r), 'contaminados', sum(x['contaminado'] for x in r))
    if pg and os.environ.get('PGPASSWORD'):
        from psycopg2.extras import execute_values
        cn = conectar_pg(); cur = cn.cursor(); [cur.execute(x) for x in ddl()]
        for k, r in res.items():
            cur.execute(f'DELETE FROM {BD}.{TABLA[k]} WHERE t_ms >= %s AND t_ms < %s', (t0, t1))
            if r: execute_values(cur, sql_insert(k), [tupla_pg(k, x) for x in r], page_size=2000)
        cn.commit(); cn.close(); print('PG: filas del dia sustituidas por las reconstruidas')
    return res


# ---------------------------------------------------------------- prueba sin red
class _Timeout(Exception): pass
class _Cerrado(Exception): pass


class _RelojSim:
    def __init__(self, t): self.t = t
    def ahora(self): return self.t
    def esperar(self, ev, s): self.t += s


class _WsGuion:
    """Imita websocket-client (create_connection, recv, close y sus excepciones) siguiendo un GUION con reloj simulado: sin red ni esperas reales."""
    WebSocketTimeoutException, WebSocketConnectionClosedException = _Timeout, _Cerrado
    def __init__(self, guiones, reloj, parar): self.guiones, self.reloj, self.parar, self.urls = list(guiones), reloj, parar, []

    def create_connection(self, url, timeout):
        self.urls.append(url); g = self.guiones.pop(0)
        if g[0] == 'error': self.reloj.t += g[1]; raise OSError('fallo de conexion simulado')
        s = _WsGuion.__new__(_WsGuion); s.ws, s.pasos = self, list(g[1]); s.recv = s._recv; s.close = lambda: None; return s

    def _recv(self):
        if not self.pasos: self.ws.parar.set(); raise _Timeout()                                                      # fin del guion: parada
        k, v = self.pasos.pop(0)
        if k == 'msg': self.ws.reloj.t = max(self.ws.reloj.t, v[0]); return v[1]
        if k == 'timeout': self.ws.reloj.t += v; raise _Timeout()
        if k == 'cerrar': raise _Cerrado('cerrado por el servidor (simulado)')
        return ''                                                                                                     # 'vacio'


class _WsVivo:
    """Falso con hilos y reloj REAL para la prueba de humo de grabar(): un mensaje cada 10 ms con T = ahora."""
    WebSocketTimeoutException, WebSocketConnectionClosedException = _Timeout, _Cerrado
    def create_connection(self, url, timeout):
        s = _WsVivo(); s.canal, s.k = ('bookTicker' if 'bookTicker' in url else 'aggTrade'), 0; s.recv = s._recv; s.close = lambda: None; return s

    def _recv(self):
        time.sleep(0.01); self.k += 1; T = int(time.time() * 1000)
        if self.canal == 'bookTicker':
            return '{"e":"bookTicker","u":%d,"E":%d,"T":%d,"s":"BTCUSDT","b":"100000.00","B":"1.000","a":"100000.10","A":"2.000"}' % (self.k, T, T)
        return '{"e":"aggTrade","E":%d,"s":"BTCUSDT","a":%d,"p":"100000.0","q":"0.010","f":%d,"l":%d,"T":%d,"m":false}' % (T, self.k, self.k, self.k, T)


def _sint_libro(g, T0, T1, por_min):
    """bookTicker sintético con el formato OFICIAL de USD-M (e, u, E, T, s, b, B, a, A): tiempos repetidos y actualizaciones NO válidas (cruzadas o
    bloqueadas, cantidad 0), que encadenan el OFI pero no se resumen. Devuelve [(T, E, texto)]."""
    k = int((T1 - T0) / 60000 * por_min * 1.3) + 10; T = T0 + np.cumsum(g.integers(0, 2 * 60000 // por_min + 1, k)); T = T[T < T1]; k = len(T)
    bid = 100000 + np.round(np.cumsum(g.choice([-1, 0, 0, 1], k)) * 0.1, 1); ask = bid + 0.1 * np.where(g.random(k) < 0.9, 1, g.integers(2, 6, k))
    bq, aq = np.round(g.uniform(0.001, 12, k), 3), np.round(g.uniform(0.001, 12, k), 3); x = g.random(k)
    ask = np.where(x < 0.005, bid - 0.1 * (x < 0.002), ask); bq = np.where((x >= 0.005) & (x < 0.008), 0.0, bq); E = T + g.integers(0, 4, k)
    u = 9_000_000_000 + np.cumsum(g.integers(1, 30, k))
    return [(int(T[i]), int(E[i]), '{"e":"bookTicker","u":%d,"E":%d,"T":%d,"s":"BTCUSDT","b":"%.2f","B":"%.3f","a":"%.2f","A":"%.3f"}'
             % (u[i], E[i], T[i], bid[i], bq[i], ask[i], aq[i])) for i in range(k)]


def _sint_flujo(g, T0, T1, por_min, a0, salto_en=None, salto=0):
    """aggTrade sintético con el formato OFICIAL (e, E, s, a, p, q, f, l, T, m); `salto` ids sin enviar antes del mensaje salto_en."""
    k = int((T1 - T0) / 60000 * por_min * 1.3) + 10; T = T0 + np.cumsum(g.integers(0, 2 * 60000 // por_min + 1, k)); T = T[T < T1]; k = len(T)
    p = 100000 + np.round(np.cumsum(g.choice([-1, 0, 1], k)) * 0.1, 1); q = np.round(g.uniform(0.001, 3, k), 3); mk = g.random(k) < 0.5
    a = a0 + np.arange(k) + (np.arange(k) >= (salto_en if salto_en is not None else k)) * salto; E = T + g.integers(0, 4, k)
    return [(int(T[i]), int(E[i]), '{"e":"aggTrade","E":%d,"s":"BTCUSDT","a":%d,"p":"%.1f","q":"%.3f","f":%d,"l":%d,"T":%d,"m":%s}'
             % (E[i], a[i], p[i], q[i], 3 * a[i], 3 * a[i] + 2, T[i], 'true' if mk[i] else 'false')) for i in range(k)]


def _sint_prof(g, T0, n_ev, u0, a0):
    """Libro VERDADERO (enteros: décimas de USD y milésimas de BTC) con altas, retiradas y operaciones agresivas contra el mejor nivel (20 % con una parte
    RPI que no toca el libro publicado; una sin el campo nq). Devuelve: libro inicial, eventos depthUpdate OFICIALES (e, E, T, s, U, u, pu, b, a) [(T, E,
    texto)], aggTrades [(T, E, texto)] y la VERDAD {(minuto, lado, precio): [altas - retiradas, cubeta con el libro anterior a su último cambio]}."""
    B = {10_000 - i: int(g.integers(1, 3000)) for i in range(90)}; A = {10_001 + i: int(g.integers(1, 3000)) for i in range(90)}  # precio ≈ 1000: 1 tick = 1 pb (todas las cubetas)
    ini, ev, tr, ver, u, a, sin_nq = (dict(B), dict(A)), [], [], {}, u0, a0, True
    for i in range(n_ev):
        T = T0 + 100 * i; m = T // 60000; bb, ba = max(B) / 10, min(A) / 10; toc = set()
        def cambio(lado, p, dq):
            x = ver.setdefault((m, lado, p), [0, None]); x[0] += dq; toc.add((lado, p))
        for _ in range(int(g.integers(1, 5))):                                                                       # altas (a veces mejorando el precio)
            lado = 'b' if g.random() < .5 else 'a'; L = B if lado == 'b' else A
            p = max(B) - int(g.integers(-1, 30)) if lado == 'b' else min(A) + int(g.integers(-1, 30))
            p = min(p, min(A) - 1) if lado == 'b' else max(p, max(B) + 1); q = int(g.integers(1, 2000)); L[p] = L.get(p, 0) + q; cambio(lado, p, q)
        for _ in range(int(g.integers(1, 4))):                                                                       # retiradas
            lado = 'b' if g.random() < .5 else 'a'; L = B if lado == 'b' else A; mejor = max(B) if lado == 'b' else min(A)
            ps = sorted(p for p in L if abs(p - mejor) <= 40); p = ps[int(g.integers(len(ps)))]; q = min(L[p], int(g.integers(1, 3000)))
            L[p] -= q; L[p] or L.pop(p); cambio(lado, p, -q)
        if g.random() < 0.5:                                                                                         # operación agresiva contra el mejor nivel
            lado = 'b' if g.random() < .5 else 'a'; L = B if lado == 'b' else A; p = max(B) if lado == 'b' else min(A); q = min(L[p], int(g.integers(1, 1500)))
            L[p] -= q; L[p] or L.pop(p); cambio(lado, p, 0); rpi = int(g.integers(1, 500)) if g.random() < 0.2 else 0; a += 1
            nq = '' if (sin_nq and not rpi and i > 700) else ',"nq":"%.3f"' % (q / 1000); sin_nq = sin_nq and nq != ''
            tr.append((T, T + 1, '{"e":"aggTrade","E":%d,"s":"BTCUSDT","a":%d,"p":"%.1f","q":"%.3f"%s,"f":%d,"l":%d,"T":%d,"m":%s}'
                       % (T + 1, a, p / 10, (q + rpi) / 1000, nq, a, a, T, 'true' if lado == 'b' else 'false')))
        for lado, p in toc: ver[(m, lado, p)][1] = cubeta(lado, p / 10, bb, ba)
        pu = u; U = u + 1; u = U + int(g.integers(0, 5))
        niv = lambda l, L: [['%.1f' % (p / 10), '%.3f' % (L.get(p, 0) / 1000)] for (ll, p) in sorted(toc) if ll == l]
        ev.append((T, T + 2, json.dumps({'e': 'depthUpdate', 'E': T + 2, 'T': T, 's': 'BTCUSDT', 'U': U, 'u': u, 'pu': pu, 'b': niv('b', B), 'a': niv('a', A)},
                                        separators=(',', ':'))))
    return ini, ev, tr, ver


def _libro_tras(ini, ev, k):
    """Libro verdadero tras el evento k (texto del snapshot REST, como /fapi/v1/depth)."""
    B, A = {p / 10: q / 1000 for p, q in ini[0].items()}, {p / 10: q / 1000 for p, q in ini[1].items()}; o = None
    for _, _, t in ev[:k + 1]:
        o = json.loads(t)
        for nivs, L in ((o['b'], B), (o['a'], A)):
            for ps, qs in nivs:
                if float(qs) > 0: L[float(ps)] = float(qs)
                else: L.pop(float(ps), None)
    s = lambda L, rev: [['%.1f' % p, '%.3f' % L[p]] for p in sorted(L, reverse=rev)]
    return B, A, json.dumps({'lastUpdateId': o['u'], 'E': o['E'], 'T': o['T'], 'bids': s(B, True), 'asks': s(A, False)}, separators=(',', ':'))


def _csv_libro(ms):
    """Los MISMOS mensajes en el formato del CSV histórico de data.binance.vision (las cadenas tal cual)."""
    ls = ['update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time']
    ls += [f"{d['u']},{d['b']},{d['B']},{d['a']},{d['A']},{d['T']},{d['E']}" for d in (json.loads(t) for _, _, t in ms)]; return io.StringIO('\n'.join(ls) + '\n')


def _csv_flujo(ms):
    ls = ['agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker']
    ls += [f"{d['a']},{d['p']},{d['q']},{d['f']},{d['l']},{d['T']},{str(d['m']).lower()}" for d in (json.loads(t) for _, _, t in ms)]; return io.StringIO('\n'.join(ls) + '\n')


def _miembros(f):
    b, out = open(f, 'rb').read(), []
    while b: z = zlib.decompressobj(31); out.append(z.decompress(b).decode('utf-8')); b = z.unused_data
    return out


def _iguales(a, b):
    """Filas iguales columna a columna (NaN == NaN)."""
    return len(a) == len(b) and all(set(x) == set(y) and all((es_nan(x[k]) and es_nan(y[k])) or x[k] == y[k] for k in x) for x, y in zip(a, b))


def prueba():
    """(1) libro: silencio de 60 s en una ruta sin datos -> cambio de ruta; 8 min de datos que cruzan las 00:00 UTC (con no válidas, basura y un mensaje
    de control); cierre remoto; 2 fallos de conexión con espera exponencial; reconexión con un tardío. Resumen == H.resumir_csv sobre los MISMOS mensajes.
    (2) flujo: ids saltados, un trade REPETIDO, recv vacío, reconexión con 500 ids perdidos; resumen == filas_flujo. (3) crudo: un miembro gzip por minuto,
    líneas y eventos completos, truncado detectado. (4) reconstrucción desde el crudo == en vivo; reinicio del proceso a mitad de minuto: dos filas
    parciales en vivo -> UNA reconstruida. (5) depth: snapshot VIEJO -> otro, U/u/pu, hueco -> resincronización, libro local == libro verdadero, proxies
    netos == altas - retiradas verdaderas (cruce con aggTrade, RPI, repetido) en los minutos limpios, punto de control al cambiar de día (el día se
    reconstruye solo con su crudo). (6) ventana_limpia. (7) PARAR persistente y grabar() con hilos y reloj real. Todo en un directorio temporal; sin red ni PG."""
    global LOGS
    t_ini = time.time(); g = np.random.default_rng(20261021); ok = True; MIN = 60000
    with tempfile.TemporaryDirectory(prefix='grabador_vivo_prueba_') as tmp:
        LOGS = os.path.join(tmp, 'logs'); D = int(datetime(2025, 12, 31, tzinfo=timezone.utc).timestamp() * 1000); D1 = D + 86_400_000
        hm = lambda h, m, s=0: D + (h * 3600 + m * 60) * 1000 + int(s * 1000)
        r_de = lambda E: (E + int(g.integers(5, 60))) / 1000; paso = lambda ms: [('msg', (r_de(E), t)) for T, E, t in ms]
        # ---- (1) libro
        m2 = _sint_libro(g, hm(23, 55, 10), hm(24, 3), 3000); m5 = _sint_libro(g, hm(24, 5), hm(24, 7, 30), 3000)
        i6 = next(i for i, x in enumerate(m5) if x[0] >= hm(24, 6)); tard = next(x for x in m5 if x[0] >= hm(24, 5, 30))      # un mensaje de 00:05 que llega en 00:06
        m5_env = m5[:i6 + 1] + [(tard[0], m5[i6][1], tard[2])] + m5[i6 + 1:]
        p2 = paso(m2); p2.insert(100, ('msg', (p2[99][1][0], 'hola, no soy JSON'))); p2.insert(2000, ('msg', (p2[1999][1][0], '{"result":null,"id":1}')))
        reloj = _RelojSim(hm(23, 54) / 1000); parar = threading.Event(); cola = queue.Queue()
        fws = _WsGuion([('ok', [('timeout', 5)] * 13), ('ok', p2 + [('cerrar', None)]), ('error', 50), ('error', 50), ('ok', paso(m5_env))], reloj, parar)
        Conexion('bookTicker', ('url0_sin_datos', 'url1'), cola, parar, fws, reloj).run(); items_l = list(cola.queue)
        # ---- (2) flujo (con un trade repetido)
        f1 = _sint_flujo(g, hm(23, 58), hm(24, 1, 30), 300, 7_000_000, salto_en=400, salto=3); a1 = json.loads(f1[-1][2])['a']
        f2 = _sint_flujo(g, hm(24, 3, 10), hm(24, 4), 300, a1 + 501); pf1 = paso(f1); pf1.insert(51, ('msg', (pf1[50][1][0], f1[50][2])))
        reloj2 = _RelojSim(hm(23, 57, 50) / 1000); parar2 = threading.Event(); cola2 = queue.Queue()
        fws2 = _WsGuion([('ok', pf1 + [('vacio', None)]), ('ok', paso(f2))], reloj2, parar2)
        Conexion('aggTrade', ('url_flujo',), cola2, parar2, fws2, reloj2).run(); items_f = list(cola2.queue)
        P = Procesador(tmp, None, ('bookTicker', 'aggTrade'))
        for it in sorted(items_l + items_f, key=lambda x: x[1]): P.procesar(it)                                       # orden de recepción (estable)
        P.cerrar()
        vivo = [x for dd in (dia(D), dia(D1)) for x in leer_csv(os.path.join(tmp, 'bookTicker', f'{dd}_1m.csv'))]
        en_D = lambda ms, d0: [x for x in ms if d0 <= x[0] < d0 + 86_400_000]
        RD = H.resumir_csv(_csv_libro(en_D(m2, D)), D); Ra = H.resumir_csv(_csv_libro(en_D(m2, D1)), D1); Rb = H.resumir_csv(_csv_libro(m5), D1)
        esp = [(RD, (x['t_ms'] - D) // MIN) if x['t_ms'] < D1 else ((Ra if x['t_ms'] < hm(24, 3) else Rb), (x['t_ms'] - D1) // MIN) for x in vivo]
        A_ = np.array([[float(x[c]) for c in H.COLS_MIN] for x in vivo]); B_ = np.array([[float(R[c][i]) for c in H.COLS_MIN] for R, i in esp])
        exacto = bool(np.array_equal(A_, B_, equal_nan=True)); dif = float(np.nanmax(np.abs(A_ - B_))) if np.isfinite(A_ - B_).any() else 0.0
        t_ok = [x['t_ms'] for x in vivo] == list(range(hm(23, 55), hm(24, 8), MIN)); vac = [x['t_ms'] for x in vivo if x['n'] == 0] == [hm(24, 3), hm(24, 4)]
        s = lambda c: sum(x[c] for x in vivo); n_ok = s('n') == sum(1 for _, _, t in m2 + m5 for d in [json.loads(t)] if float(d['b']) < float(d['a']) and float(d['B']) > 0 and float(d['A']) > 0)
        cal_ok = (s('n_tardio'), s('n_reinicio'), s('n_retro')) == (1, 3, 0) and [x['t_ms'] for x in vivo if x['n_reinicio']] == [hm(23, 55), hm(24, 0), hm(24, 5)]
        cont_ok = all(x['contaminado'] == int(x['n_eventos'] > 0 or x['n_tardio'] > 0 or x['n'] == 0) for x in vivo) and s('contaminado') < len(vivo)
        print(f'(1) libro: {len(vivo)} minutos 23:55->00:07 contiguos {t_ok}; vacios 00:03-00:04 {vac}; n == validas {n_ok}; tardios/reinicios/retro {cal_ok}; contaminado {cont_ok}')
        print(f'    resumen == hl2h_bookticker.resumir_csv: bit a bit {exacto} (max |dif| {dif:.3g}) en {len(H.COLS_MIN)} columnas; rutas {fws.urls}')
        ok &= t_ok and vac and n_ok and cal_ok and cont_ok and exacto and fws.urls == ['url0_sin_datos'] + ['url1'] * 4
        viv_f = [x for dd in (dia(D), dia(D1)) for x in leer_csv(os.path.join(tmp, 'aggTrade', f'{dd}_1m.csv'))]
        Ef = {r[1]: r[2:] for r in filas_flujo(pd.read_csv(_csv_flujo(f1 + f2)))}
        cmp_f = [tuple(x[c] for c in FLUJO) == tuple(Ef[x['t_ms']]) for x in viv_f if x['n_ops']]
        vac_f = [hm(24, 2)] + list(range(hm(24, 4), hm(24, 8), MIN))                    # 00:02 sin operaciones; 00:04-00:07: su guion acabó y el reloj (libro hasta 00:07:30) los cierra vacíos
        f_ok = all(cmp_f) and len(cmp_f) == len(Ef) and [x['t_ms'] for x in viv_f if x['n_ops'] == 0] == vac_f and sum(x['ids_perdidos'] for x in viv_f) == 503 and \
            sum(x['n_dup'] for x in viv_f) == 1 and all(x['contaminado'] for x in viv_f if x['n_ops'] == 0 or x['n_dup'])
        print(f'(2) flujo: {sum(cmp_f)}/{len(Ef)} minutos identicos bit a bit a cargar_pg_nuevo.filas_flujo (con 1 trade repetido descartado);'
              f' sin operaciones con n_ops 0 y contaminados; ids_perdidos {sum(x["ids_perdidos"] for x in viv_f)} (3 + 500) -> {f_ok}')
        ok &= f_ok
        # ---- (3) crudo
        def lineas(k): return [json.loads(l) for dd in (dia(D), dia(D1)) for l in gzip.open(os.path.join(tmp, k, f'{dd}.jsonl.gz'), 'rt', encoding='utf-8')]
        Ll, Lf = lineas('bookTicker'), lineas('aggTrade'); evs = [x['ev'] for x in Ll if 'ev' in x]
        esp_ev = ['conectado', 'silencio_60s', 'reconexion', 'conectado', 'cerrado', 'reconexion', 'error', 'reconexion', 'error', 'reconexion', 'conectado', 'parada']
        mem_ok = True
        for k in ('bookTicker', 'aggTrade'):
            for dd, d0 in ((dia(D), D), (dia(D1), D1)):
                mins = [{json.loads(l)['r'] // MIN for l in mb.splitlines()} for mb in _miembros(os.path.join(tmp, k, f'{dd}.jsonl.gz'))]
                mem_ok &= all(len(x) == 1 for x in mins) and all(a < b for a, b in zip([min(x) for x in mins], [min(x) for x in mins][1:])) and \
                    all(d0 <= min(x) * MIN < d0 + 86_400_000 for x in mins)
        cr_ok = sum('m' in x for x in Ll) == len(m2) + len(m5_env) and sum('c' in x for x in Ll) == 2 and evs == esp_ev and \
            Ll[next(i for i, x in enumerate(Ll) if 'm' in x)]['m'] == json.loads(m2[0][2]) and sum('m' in x for x in Lf) == len(f1) + len(f2) + 1 and \
            [x['ev'] for x in Lf if 'ev' in x] == ['conectado', 'cerrado', 'reconexion', 'conectado', 'parada'] and mem_ok
        fz = os.path.join(tmp, 'truncado.jsonl.gz'); shutil.copy(os.path.join(tmp, 'bookTicker', f'{dia(D1)}.jsonl.gz'), fz)
        with open(fz, 'ab') as h: h.write(gzip.compress(b'{"r":1,"ev":"x"}\n' * 50)[:-12])
        nt, _, tr = leer_crudo(fz); tr_ok = bool(tr) and nt['m'] == sum('m' in x for x in Ll if x['r'] >= D1)
        bpm = os.path.getsize(os.path.join(tmp, 'bookTicker', f'{dia(D)}.jsonl.gz')) / sum(1 for x in Ll if 'm' in x and x['r'] < D1)
        tp = tupla_pg('bookTicker', vivo[8]); pg_ok = len(tp) == sql_insert('bookTicker').split('(')[1].count(',') + 1 and None in tp and \
            all(len(tupla_pg('aggTrade', x)) == len(COLS['aggTrade']) for x in viv_f) and len(ddl()) == 2 * len(CANALES)
        print(f'(3) crudo: lineas, basura/control y eventos completos {cr_ok}; un miembro gzip por minuto y por dia {mem_ok}; truncado detectado {tr_ok};'
              f' {bpm:.0f} B/mensaje bookTicker (sintetico); tuplas PG (NaN -> NULL) {pg_ok}')
        ok &= cr_ok and tr_ok and pg_ok
        # ---- (4) reconstrucción: un solo proceso (== en vivo) y reinicio del proceso a mitad de minuto (dos parciales -> una fila)
        rec_ok = True
        for dd in (dia(D), dia(D1)):
            rr = reconstruir(dd, tmp, pg=False)
            for k in ('bookTicker', 'aggTrade'): rec_ok &= _iguales(rr[k], leer_csv(os.path.join(tmp, k, f'{dd}_1m.csv')))
        dr = os.path.join(tmp, 'reinicio'); X = hm(12, 0); ml = _sint_libro(g, X, X + 3 * MIN, 3000); mf = _sint_flujo(g, X, X + 3 * MIN, 300, 1)
        its = sorted([('bookTicker', E + 20, 'm', t) for T, E, t in ml] + [('aggTrade', E + 20, 'm', t) for T, E, t in mf], key=lambda x: x[1]); corte = X + 90_000
        for parte, (a_, b_) in enumerate(((X - 5000, corte), (corte + 2000, X + 4 * MIN))):                          # 2 s perdidos en el reinicio
            Pr = Procesador(dr, None, ('bookTicker', 'aggTrade'))
            for k in ('bookTicker', 'aggTrade'): Pr.procesar((k, a_, 'ev', ('conectado', 'falso')))
            for it in its:
                if a_ <= it[1] < b_: Pr.procesar(it)
            if parte == 0:
                for k in ('bookTicker', 'aggTrade'): Pr.procesar((k, corte, 'ev', ('parada', '')))
            Pr.cerrar()
        dd = dia(X); vl = {k: leer_csv(os.path.join(dr, k, f'{dd}_1m.csv')) for k in ('bookTicker', 'aggTrade')}; rr = reconstruir(dd, dr, pg=False)
        par = lambda k, t: [x for x in vl[k] if x['t_ms'] == t]; t1m = X + MIN
        rei_ok = all(len(par(k, t1m)) == 2 and len([x for x in rr[k] if x['t_ms'] == t1m]) == 1 for k in vl) and \
            next(x['n'] for x in rr['bookTicker'] if x['t_ms'] == t1m) == sum(x['n'] for x in par('bookTicker', t1m)) and \
            next(x['n_ops'] for x in rr['aggTrade'] if x['t_ms'] == t1m) == sum(x['n_ops'] for x in par('aggTrade', t1m)) and \
            all(_iguales([x for x in rr[k] if x['t_ms'] == X + 2 * MIN], par(k, X + 2 * MIN)) for k in vl)
        print(f'(4) reconstruir() desde el crudo == en vivo (2 dias x 2 canales, todas las columnas) {rec_ok}; reinicio a mitad de minuto: 2 filas parciales'
              f' en vivo -> 1 reconstruida con n = suma de las partes, y el minuto siguiente identico {rei_ok}')
        ok &= rec_ok and rei_ok
        # ---- (5) depth@100ms: libro local, resincronización y proxies netos
        dp = os.path.join(tmp, 'prof'); T0 = D1 - 3 * MIN; NEV, GAP = 3000, 1300
        ini, ev, trs, ver = _sint_prof(g, T0, NEV, 50_000_000, 900_000); us = [json.loads(t)['u'] for _, _, t in ev]; llamadas = []
        Pp = Procesador(dp, None, ('aggTrade', 'depth'), pedir_snap=lambda: llamadas.append(1) or
                        _libro_tras(ini, ev, 0 if len(llamadas) == 1 else min(us.index(Pp.res['depth'].u_visto) + 4, NEV - 1))[2])
        reloj3, parar3, cola3 = _RelojSim(T0 / 1000), threading.Event(), queue.Queue(); pev = paso([x for i, x in enumerate(ev) if i >= 2 and i != GAP])
        Conexion('depth', ('url_depth',), cola3, parar3, _WsGuion([('ok', pev)], reloj3, parar3), reloj3).run(); it_d = list(cola3.queue)
        reloj4, parar4, cola4 = _RelojSim(T0 / 1000), threading.Event(), queue.Queue(); ptr = paso(trs); ptr.insert(301, ('msg', (ptr[300][1][0], trs[300][2])))
        Conexion('aggTrade', ('url_flujo',), cola4, parar4, _WsGuion([('ok', ptr)], reloj4, parar4), reloj4).run(); it_t = list(cola4.queue)
        for it in sorted(it_d + it_t, key=lambda x: x[1]): Pp.procesar(it)
        Pp.cerrar(); Q = Pp.res['depth']; Bv, Av, _ = _libro_tras(ini, ev, NEV - 1); mv = (max(Bv) + min(Av)) / 2                # misma poda del 1 %
        Bv, Av = {p: q for p, q in Bv.items() if p >= mv * (1 - PODA)}, {p: q for p, q in Av.items() if p <= mv * (1 + PODA)}
        vp = [x for dd in (dia(D), dia(D1)) for x in (leer_csv(os.path.join(dp, 'depth', f'{dd}_1m.csv')) if os.path.exists(os.path.join(dp, 'depth', f'{dd}_1m.csv')) else [])]
        limpios = [x['t_ms'] for x in vp if not x['contaminado']]; px_ok = True
        for x in vp:
            if x['contaminado']: continue
            mm = x['t_ms'] // MIN; vv = {k: 0.0 for k in PROXY}
            for (m_, lado, p), (neto, cub) in ver.items():
                if m_ == mm and cub is not None and neto: vv[f'{"add" if neto > 0 else "ret"}_{lado}{cub}'] += abs(neto) / 1000
            px_ok &= all(abs(x[k] - vv[k]) < 1e-6 for k in PROXY) and x['exec_sin_nivel'] == 0 and x['n_cruzado'] == 0 and \
                x['exec_nivel'] > 0 and sum(x[k] > 0 for k in PROXY) >= 12                                          # no vacío: hubo cruce y casi todas las cubetas
        sv = lambda c: sum(x[c] for x in vp)
        d_ok = Q.B == Bv and Q.A == Av and (sv('n_snap'), sv('n_resync')) == (3, 1) and limpios == [T0 + MIN, D1] and px_ok and \
            sv('n_rpi') > 0 and sv('n_sin_nq') == 1 and sum(x['n_dup'] for x in leer_csv(os.path.join(dp, 'aggTrade', f'{dia(D)}_1m.csv'))) == 1
        nraw = sum(leer_crudo(os.path.join(dp, 'depth', f'{dd}.jsonl.gz'))[0]['snap'] for dd in (dia(D), dia(D1)))
        ncp = leer_crudo(os.path.join(dp, 'depth', f'{dia(D1)}.jsonl.gz'))[0]['libro']
        rp_ok = all(_iguales(reconstruir(dd, dp, pg=False)['depth'], leer_csv(os.path.join(dp, 'depth', f'{dd}_1m.csv'))) for dd in (dia(D), dia(D1)))
        solo = reconstruir(dia(D1), dp, pg=False, cola_min=0)['depth']; cp_ok = ncp == 1 and _iguales(solo, [x for x in vp if x['t_ms'] >= D1])
        print(f'(5) depth: libro local == verdadero {Q.B == Bv and Q.A == Av}; snapshots {sv("n_snap")} (1 viejo descartado) y resincronizaciones'
              f' {sv("n_resync")} (hueco pu); minutos limpios {[(t - T0) // MIN for t in limpios]} de 0-4 (0 sincroniza, 2 hueco, 4 parada)'
              f' con proxies netos == altas - retiradas verdaderas {px_ok}'
              f' (RPI {sv("n_rpi")}, sin nq {sv("n_sin_nq")}, repetido descartado) -> {d_ok}')
        print(f'    crudo: {nraw} snapshots y {ncp} punto de control; reconstruir == en vivo {rp_ok}; el dia nuevo SOLO con su crudo (punto de control) == en vivo {cp_ok}')
        ok &= d_ok and nraw == 3 and rp_ok and cp_ok and sv('n_desconocido') == 0
        Z = Profundidad(); t5 = D1 + 7 * MIN; ev_ = lambda U, pu, b: {'e': 'depthUpdate', 'E': t5 + 1, 'T': t5, 's': SIM, 'U': U, 'u': U, 'pu': pu, 'b': b, 'a': []}
        Z.evento('conectado', t5); Z.dato(ev_(10, 9, []), t5)                                                          # rango conocido: snapshot de 1000 niveles
        Z.snapshot({'lastUpdateId': 10, 'bids': [['%.1f' % (100000 - 0.1 * i), '1.000'] for i in range(SNAP_NIVELES + 1) if i != 500],
                    'asks': [['%.1f' % (100000.1 + 0.1 * i), '1.000'] for i in range(SNAP_NIVELES)]}, t5)
        for U, b in ((11, [['99800.0', '1.000']]), (12, [['99800.0', '3.000']]), (13, [['99950.0', '2.000']])): Z.dato(ev_(U, U - 1, b), t5)
        zn = Z.acc[t5 // MIN]; z_ok = Z.estado == 'sync' and zn['n_desconocido'] == 1 and zn['niv'][('b', 99800.0)][0] == 2.0 and zn['niv'][('b', 99950.0)][0] == 2.0
        print(f'    rango conocido: 1.a actualizacion fuera del snapshot sin delta (n_desconocido 1), la 2.a con delta; hueco dentro del rango = 0 conocido -> {z_ok}'); ok &= z_ok
        # ---- (6) ventana_limpia
        vl_ok = ventana_limpia([t * MIN for t in (0, 1, 2, 3, 4, 6, 7, 8, 9)], [0, 0, 1, 0, 0, 0, 0, 0, 0], 3).tolist() == [False] * 7 + [True, True]
        print(f'(6) ventana_limpia (falta un minuto y otro contaminado, W = 3) {vl_ok}'); ok &= vl_ok
        # ---- (7) PARAR persistente y humo con hilos y reloj real
        ds = os.path.join(tmp, 'parar'); os.makedirs(ds); open(os.path.join(ds, 'PARAR'), 'w').close()
        grabar(d=ds, liq=False, prof=False, ws=_WsVivo(), urls={k: (f'falso_{k}',) for k in CANALES}, _seg=3)
        p1 = os.path.exists(os.path.join(ds, 'PARAR')) and not os.path.exists(os.path.join(ds, 'bookTicker')); os.remove(os.path.join(ds, 'PARAR'))
        threading.Timer(1.5, lambda: open(os.path.join(ds, 'PARAR'), 'w').close()).start(); th = time.time()
        grabar(d=ds, liq=False, prof=False, ws=_WsVivo(), urls={k: (f'falso_{k}',) for k in CANALES}, _seg=30); th = time.time() - th
        nh = {k: leer_crudo(os.path.join(ds, k, f'{dia(time.time() * 1000)}.jsonl.gz')) for k in ('bookTicker', 'aggTrade')}
        fh = {k: sum(len(leer_csv(os.path.join(ds, k, x))) for x in os.listdir(os.path.join(ds, k)) if x.endswith('_1m.csv')) for k in nh}
        lg = open(os.path.join(ds, 'logs', os.listdir(os.path.join(ds, 'logs'))[0]), encoding='utf-8').read()
        h_ok = p1 and th < 8 and os.path.exists(os.path.join(ds, 'PARAR')) and 'FIN (fichero PARAR' in lg and 'PARAR presente al arrancar' in lg and \
            all(nh[k][0]['m'] > 50 and nh[k][1].get('conectado') == 1 and nh[k][1].get('parada') == 1 and fh[k] >= 1 for k in nh)
        print(f'(7) PARAR al arrancar: no graba y se conserva {p1}; PARAR durante grabar() con hilos: para en {th:.1f} s y se conserva; mensajes'
              f' {[nh[k][0]["m"] for k in nh]}, filas {list(fh.values())} -> {h_ok}')
        ok &= h_ok
        print('--- estado() del directorio de prueba (solo conteos):'); estado(tmp, pg=False)
    print(f'PRUEBA_{"OK" if ok else "FALLO"} en {time.time() - t_ini:.1f} s')
    if not ok: sys.exit(1)


if __name__ == '__main__':
    acc = sys.argv[1]; arg = sys.argv[2:]
    if acc == 'grabar': grabar(int(arg[0]) if arg else 0, arg[1] if len(arg) > 1 else DIR, (arg[2] if len(arg) > 2 else '1') != '0', (arg[3] if len(arg) > 3 else '1') != '0')
    elif acc == 'estado': estado(*arg[:1])
    elif acc == 'cargar': cargar(*arg[:1])
    elif acc == 'reconstruir': reconstruir(arg[0], *arg[1:2])
    elif acc == 'prueba': prueba()
