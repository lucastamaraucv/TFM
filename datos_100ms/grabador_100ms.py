"""Grabador en vivo de BTCUSDT (futuros) con DETALLE DE 100 ms, en SQLite. Sale de tia1s_grabador_sqlite.py; guarda lo mismo y además lo que necesita RG.

Qué guarda, un archivo por día UTC (datos/btc_100ms_AAAA-MM-DD.sqlite):
- vivo_fut_rasgos_1s: los 10 rasgos por segundo, con la MISMA tabla y la misma fórmula que el grabador anterior (tia1s_rasgos_vivo.py).
  OJO con pe60: la columna guardada se calcula sobre r1; las redes se entrenaron con pe60 calculado sobre el precio medio. Se rehace desde `mid` con leer_100ms.pe60_entrenamiento;
- tramos_100ms: por cada segundo T, los 10 tramos de 100 ms de [T − 1 s, T) con 14 canales (rejilla_100ms.py), la misma definición que los datos con los que se entrenó RG;
- meta y resumen: canales, unidades, versión y conteos del día.
Mejoras sobre el grabador anterior:
- DOS conexiones del libro a la vez. Se juntan por update_id; si una se cae (Binance corta cada conexión a las 24 h), la otra sigue y no se corta la serie. Un segundo se cierra
  cuando lo han pasado TODAS las conexiones sanas, y se cuenta cuántas actualizaciones llegaron por una sola (n_solo_una; NULL si solo había una conexión sana);
- los sucesos que llegan después de cerrar su segundo dejan ok = 0 en los segundos afectados (hasta que entren 50 trades nuevos, que son los que usa el TFI);
- los sucesos se ordenan por (tiempo, id) al cerrar cada segundo, igual que en los archivos históricos;
- cada día terminado queda en un solo archivo cerrado, con su SHA-256 en datos/SHA256_dias.txt: se puede copiar sin parar el grabador;
- pide a Windows que no suspenda la PC mientras graba (no evita cerrar la tapa ni apagarla);
- --resumen enseña la cobertura por día con conteos, sin mostrar precios ni rasgos.
Fuentes públicas de Binance USDⓈ-M, sin claves. Trades por WS, con relleno REST de los huecos de ids.
Un segundo T se cierra cuando la marca de agua del libro pasó T + GRACIA_MS y la de trades pasó T. Nunca se cierra solo por reloj.
Uso: python grabador_100ms.py [--minutos N] [--trades auto|rest] [--resumen] [--datos CARPETA]"""
from __future__ import annotations

import argparse, asyncio, bisect, ctypes, glob, hashlib, json, logging, logging.handlers, math, os, signal, sys, threading, time
from collections import deque
from datetime import datetime, timezone

AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import sqlite3
import numpy as np
import requests
from websockets.asyncio.client import connect

import tia1s_rasgos_vivo as RV
import rejilla_100ms as RJ

VERSION = '100ms-7 (23/12/2026)'

URLS_LIBRO = ('wss://fstream.binance.com/public/ws/btcusdt@bookTicker', 'wss://fstream.binance.com/ws/btcusdt@bookTicker')
URLS_TRADES = ('wss://fstream.binance.com/market/stream?streams=btcusdt@aggTrade/btcusdt@markPrice@1s',
               'wss://fstream.binance.com/market/ws/btcusdt@aggTrade', 'wss://fstream.binance.com/ws/btcusdt@aggTrade')
REST_AGG = 'https://fapi.binance.com/fapi/v1/aggTrades'
BASE = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else AQUI
DIR = LATIDO = PARAR = LOG = SUMAS = ''


def poner_carpeta(d: str) -> None:
    global DIR, LATIDO, PARAR, LOG, SUMAS
    DIR = d.replace(chr(92), '/'); LATIDO, PARAR, LOG, SUMAS = (DIR + x for x in ('/grabador_estado.json', '/grabador_parar', '/grabador.log', '/SHA256_dias.txt'))


poner_carpeta(BASE + '/datos')
RUTA_DIA = lambda dia: f'{DIR}/btc_100ms_{dia}.sqlite'
TABLA = 'vivo_fut_rasgos_1s'; FUENTE = 'vivo'
GRACIA_MS = 150; ESPERA_TRADES_MS = 500; VIVO_TRADES_S = 1.5; SILENCIO_LIBRO_S = 15; SILENCIO_TRADES_S = 15; SIN_AGG_S = 60; PRIMER_TRADE_S = 15
REST_CADA_S = 1.0; REST_MODO_S = 300; MAX_RELLENO = 20_000; TRADES_CAIDOS_S = 30; RELEVO_S = 12 * 3600; MUDA_S = 2.0
COLS = ('fuente', 't_ms', 'dia', 'mid', 'bid', 'ask', 'edad') + RV.NOMBRES + ('pe60',)
SQL_INS = (f"INSERT INTO {TABLA} ({', '.join(COLS)}) VALUES ({', '.join(['?'] * len(COLS))}) ON CONFLICT (fuente, t_ms) DO UPDATE SET "
           + ', '.join(f'{c} = excluded.{c}' for c in COLS[2:]))
SQL_OBJ = {h: f"UPDATE {TABLA} SET d{h} = ?, valido{h} = ? WHERE fuente = '{FUENTE}' AND t_ms = ?" for h in RV.HS}
SQL_CREAR = (f"CREATE TABLE IF NOT EXISTS {TABLA} (fuente TEXT NOT NULL, t_ms INTEGER NOT NULL, dia TEXT, mid REAL, bid REAL, ask REAL, edad INTEGER, "
             + ', '.join(f'{c} REAL' for c in RV.NOMBRES) + ", pe60 REAL, "
             + ', '.join(f'd{h} REAL, valido{h} INTEGER' for h in RV.HS) + ", PRIMARY KEY (fuente, t_ms))")

SQL_CREAR_100 = 'CREATE TABLE IF NOT EXISTS tramos_100ms (t_ms INTEGER PRIMARY KEY, ok INTEGER NOT NULL, n_libro INTEGER, n_trades INTEGER, n_solo_una INTEGER, datos BLOB NOT NULL)'
SQL_INS_100 = 'INSERT OR REPLACE INTO tramos_100ms (t_ms, ok, n_libro, n_trades, n_solo_una, datos) VALUES (?, ?, ?, ?, ?, ?)'
META = {'version': VERSION, 'canales_100ms': ','.join(RJ.CANALES), 'formato_100ms': 'zlib(float32 little-endian, 10 tramos x 14 canales, por columnas); fila i = borde t_ms - 900 + 100 i',
        'unidades': 'medio en medios ticks y spr en ticks de 0,1 USDT; cantidades en BTC; edad_mov en ms', 'estado': 'ultima actualizacion con tiempo de transaccion < borde', 'sumas': 'sucesos en [borde - 100 ms, borde)'}

log = logging.getLogger('grabador_100ms')


def dia_de(t_ms: int) -> str:
    return datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc).date().isoformat()


def no_suspender(activo: bool) -> None:
    """Pide a Windows que no suspenda la PC por inactividad mientras corre este proceso."""
    if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if activo else 0x80000000)


def ahora_ms() -> int:
    return time.time_ns() // 1_000_000


def num(x):
    """NaN/inf → NULL (como el cargador del panel)."""
    return None if x is None or not math.isfinite(x) else float(x)


def cuantil(xs, q: float, defecto: float = 0.0) -> float:
    if not xs: return defecto
    a = sorted(xs); return float(a[min(len(a) - 1, int(q * (len(a) - 1) + 0.5))])


class Silencio(Exception):
    pass


class BaseDatos:
    """Un archivo SQLite por día UTC. Una transacción por lote y archivo; si falla, se reabre y se repite el lote (las inserciones son idempotentes)."""

    def __init__(self):
        self.cn: dict = {}; self.por_cerrar: set = set(); self.cerrojo = threading.RLock()

    def _cn(self, dia: str) -> sqlite3.Connection:
        if dia not in self.cn:
            os.makedirs(DIR, exist_ok=True); c = sqlite3.connect(RUTA_DIA(dia), timeout=10, check_same_thread=False); self.cn[dia] = c
            c.execute('PRAGMA journal_mode=WAL'); c.execute('PRAGMA synchronous=FULL'); c.execute(SQL_CREAR); c.execute(SQL_CREAR_100)
            if 'n_solo_una' not in {x[1] for x in c.execute('PRAGMA table_info(tramos_100ms)')}: c.execute('ALTER TABLE tramos_100ms ADD COLUMN n_solo_una INTEGER')
            c.execute('CREATE TABLE IF NOT EXISTS meta (clave TEXT PRIMARY KEY, valor TEXT)'); c.executemany('INSERT OR IGNORE INTO meta VALUES (?, ?)', list(META.items())); c.commit()
        return self.cn[dia]

    def escribir(self, lote: list) -> None:
        with self.cerrojo: self._escribir(lote)

    def _escribir(self, lote: list) -> None:
        try:
            for it in lote:
                if it[0] == 'fila':
                    f = it[1]; dia = dia_de(f['t_ms']); c = self._cn(dia)
                    c.execute(SQL_INS, (FUENTE, f['t_ms'], dia, num(f['mid']), num(f['bid']), num(f['ask']),
                                        None if f['edad'] is None else int(min(f['edad'], 2 ** 31 - 1)), *(num(f[k]) for k in RV.NOMBRES), num(f['pe60'])))
                    A = f['tramos']; c.execute(SQL_INS_100, (f['t_ms'], int(f['ok'] and bool(np.isfinite(A).all())), f['n_libro'], f['n_trades'], f['n_solo_una'], RJ.empaquetar(A)))
                    for o in f['objetivos']: self._cn(dia_de(o['t_ms'])).execute(SQL_OBJ[o['h']], (num(o['d']), None if o['valido'] is None else int(bool(o['valido'])), o['t_ms']))
                elif it[0] == 'tardio': self._cn(dia_de(it[1])).execute('UPDATE tramos_100ms SET ok = 0 WHERE t_ms = ?', (it[1],))
                elif it[0] == 'anular': self._cn(dia_de(it[1])).execute(f"UPDATE {TABLA} SET valido1 = 0, valido5 = 0 WHERE fuente = '{FUENTE}' AND t_ms = ?", (it[1],))
                elif it[0] == 'invalidar':
                    for t in it[1]: self._cn(dia_de(t)).execute(f"UPDATE {TABLA} SET valido1 = COALESCE(valido1, 0), valido5 = COALESCE(valido5, 0) WHERE fuente = '{FUENTE}' AND t_ms = ?", (t,))
            for c in self.cn.values(): c.commit()
        except Exception:
            for c in self.cn.values():
                try: c.rollback(); c.close()
                except Exception: pass
            self.cn = {}; raise
        t = max((it[1]['t_ms'] for it in lote if it[0] == 'fila'), default=None)
        if t is not None:
            self.por_cerrar |= {d for d in self.cn if d < dia_de(t - 60_000)}                                # un minuto después de medianoche ya no hay objetivos pendientes
            for d in sorted(self.por_cerrar):                                                                # si falla no se pierde nada: los datos ya están guardados y se repite después
                try: self.cerrar_dia(d); self.por_cerrar.discard(d)
                except Exception as e: log.warning('cierre pendiente del día %s: %s', d, e)

    def cerrar_dia(self, dia: str) -> None:
        """Deja el día en un solo archivo cerrado (sin -wal ni -shm), con resumen y SHA-256."""
        c = self._cn(dia); c.execute(f"UPDATE {TABLA} SET valido1 = COALESCE(valido1, 0), valido5 = COALESCE(valido5, 0) WHERE valido1 IS NULL OR valido5 IS NULL")
        c.execute('CREATE TABLE IF NOT EXISTS resumen (clave TEXT PRIMARY KEY, valor TEXT)'); c.executemany('INSERT OR REPLACE INTO resumen VALUES (?, ?)', [(k, str(v)) for k, v in conteos(c).items()]); c.commit()
        if c.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0] or c.execute('PRAGMA journal_mode=DELETE').fetchone()[0] != 'delete': raise sqlite3.OperationalError(f'el archivo del día {dia} está en uso: se reintenta el cierre')
        c.close(); del self.cn[dia]
        h = hashlib.sha256()
        with open(RUTA_DIA(dia), 'rb') as g:
            for b in iter(lambda: g.read(1 << 20), b''): h.update(b)
        with open(SUMAS, 'a', encoding='utf-8') as g: g.write(f'{h.hexdigest()}  btc_100ms_{dia}.sqlite\n')
        log.info('día %s cerrado: %s', dia, os.path.basename(RUTA_DIA(dia)))

    def limpiar_anteriores(self) -> int:
        """Al arrancar: los días que quedaron abiertos se cierran; en el de hoy, lo pendiente pasa a no válido."""
        with self.cerrojo: return self._limpiar()

    def _limpiar(self) -> int:
        hechos = {x.split()[1] for x in open(SUMAS, encoding='utf-8') if len(x.split()) == 2 and len(x.split()[0]) == 64} if os.path.exists(SUMAS) else set(); hoy = dia_de(ahora_ms()); n = 0
        for f in sorted(glob.glob(RUTA_DIA('*'))):
            d = os.path.basename(f)[10:20]
            if d < hoy and os.path.basename(f) not in hechos:
                try: self.cerrar_dia(d)
                except Exception as e: self.por_cerrar.add(d); log.warning('cierre pendiente del día %s: %s', d, e)
            elif d == hoy: c = self._cn(d); n = c.execute(f"UPDATE {TABLA} SET valido1 = COALESCE(valido1, 0), valido5 = COALESCE(valido5, 0) WHERE valido1 IS NULL OR valido5 IS NULL").rowcount; c.commit()
        return n

    def cerrar(self):
        with self.cerrojo:                                                                                 # espera a que termine la escritura en curso
            for c in self.cn.values():
                try: c.close()
                except Exception: pass
            self.cn = {}


def conteos(c: sqlite3.Connection) -> dict:
    """Solo conteos, fechas y validez: ni precios ni rasgos."""
    n, a, b, v = c.execute(f'SELECT count(*), min(t_ms), max(t_ms), sum(valido1) FROM {TABLA}').fetchone(); m, ok = c.execute('SELECT count(*), sum(ok) FROM tramos_100ms').fetchone()
    return {'segundos': n, 'cobertura_%': round(n/864, 2), 'segundos_validos': v or 0, 'segundos_con_100ms_completo': ok or 0, 'filas_100ms': m, 'primero_ms': a, 'ultimo_ms': b}


def resumen() -> None:
    fs = sorted(glob.glob(RUTA_DIA('*'))); print(f'{"Día (UTC)":<12}{"Segundos":>10}{"Cobertura":>11}{"Válidos":>10}{"100 ms OK":>11}{"MB":>8}  Estado')
    for f in fs:
        c = sqlite3.connect(f, timeout=10); r = conteos(c); c.close()
        print(f'{os.path.basename(f)[10:20]:<12}{r["segundos"]:>10}{r["cobertura_%"]:>10.2f}%{r["segundos_validos"]:>10}{r["segundos_con_100ms_completo"]:>11}{os.path.getsize(f)/1e6:>8.1f}  {"90 % o más" if r["segundos"] >= 77_760 else "menos del 90 %"}')
    if not fs: print('Todavía no hay días grabados.')


class Grabador:
    def __init__(self, minutos: float | None, modo_trades: str = 'auto'):
        self.minutos = minutos; self.modo_trades = modo_trades; self.inicio = time.time(); self.parar = asyncio.Event(); self.fin_cola = asyncio.Event()
        self.B: RV.ConstructorRasgos1s | None = None; self.reinicios = 0; self.motivo_corte = None
        self.wm_libro = -1; self.wm_trade = -1; self.u_frente = -1; self.u_hecho = -1; self.pl: dict = {}; self.pt: list = []; self.R = None; self.con = [{'k': k, 'con': False, 'u0': None, 't': -1, 'ult': 0.0, 'desde': 0.0, 'url': None, 'cortes': 0} for k in range(2)]; self.repetidos = 0; self.tardios = 0; self.solo_una = 0; self.errores_internos = 0; self.sucio = False; self.deuda = 0; self.ult_T = 0; self.vistos: deque = deque(maxlen=60); self.desf: deque = deque(maxlen=3000); self.desf_p05 = 0.0; self.desf_p50 = 0.0
        self.libro_ult_msg = 0.0
        self.trades_fuente = None; self.trades_sano_hasta = 0.0; self.trades_url = None; self.ult_a = None; self.trades_caidos_desde = None; self._ws_entrego = False; self._sesion = None; self.trades_ult_agg = 0.0
        self.salida: deque = deque(); self.db = BaseDatos()
        self.n_libro_s = 0; self.n_trades_s = 0; self.eventos_por_s = 0; self.trades_por_s = 0
        self.filas = 0; self.ultimo_t_ms = None; self.lat: deque = deque(maxlen=600); self.lat_bin: deque = deque(maxlen=600)
        self.trades_E = -1; self.trades_ult_msg = 0.0; self.retraso_cierre_ms = 0; self.rellenos = 0; self.n_trades_rest = 0; self.errores_db = 0
        self.min: dict = {'filas': 0, 'libro': 0, 'trades': 0}; self.retraso_bucle_ms = 0.0; self.retraso_min_ms = 0.0

    # ------------------------------------------------------------------ utilidades
    def trades_sanos(self) -> bool:
        return time.time() < self.trades_sano_hasta

    def cortar(self, motivo: str) -> None:
        """Corta la serie: las filas con objetivo pendiente pasan a no válidas y el constructor se rehace con el próximo evento del libro."""
        if self.B is not None:
            pend = [t for _, t in self.B.pendientes()]
            self.salida.append(('invalidar', pend)); self.reinicios += 1
            log.warning('CORTE (%s): constructor %s, %d filas pendientes → no válidas; se reinicia con el próximo evento del libro',
                        motivo, self.B.contadores(), len(pend))
        self.B = self.R = None; self.motivo_corte = motivo; self.pl.clear(); self.pt.clear(); self.vistos.clear()
        for c in self.con: c['u0'] = None                                                                  # cada conexión debe volver a enlazar

    def nuevo_constructor(self, t_evento: int) -> None:
        t0 = (t_evento // 1000 + 1) * 1000; self.B = RV.ConstructorRasgos1s(t0); self.R = RJ.Rejilla100(t0); self.wm_libro = t_evento
        log.info('constructor nuevo: t0 = %d (%s UTC); 120 s de calentamiento sin filas válidas', t0,
                 datetime.fromtimestamp(t0 / 1000, tz=timezone.utc).strftime('%H:%M:%S'))

    def meter_trade(self, a: int, t: int, q: float, m: bool) -> None:
        if self.ult_a is not None and a <= self.ult_a: return                                          # repetido
        self.ult_a = a; self.wm_trade = max(self.wm_trade, t); self.n_trades_s += 1; self.min['trades'] += 1
        if self.B is not None: self.tardio(t); self.B.trade(t, -q if m else q); bisect.insort(self.pt, (t, a, q, m))

    # ------------------------------------------------------------------ libro (dos conexiones que se juntan por update_id)
    def tardio(self, t: int, libro: bool = False) -> None:
        """Suceso cuyo segundo ya se cerró: ese segundo y los siguientes quedan con ok = 0 hasta que entren 50 trades nuevos (el TFI usa los últimos 50)."""
        T = self.B.t_cerrado
        if T is None or t >= T: return
        self.tardios += 1; self.sucio = True; self.deuda = RV.N_TFI + 1; s = (t // 1000 + 1) * 1000
        for x in range(max(s, self.B.t0), T + 1, 1000): self.salida.append(('tardio', x))                 # el suyo y los que se cerraron después sin él
        if libro:                                                                                          # cambia el precio de cierre: también las etiquetas; la serie empieza de nuevo
            for x in range(max(s - 5000, self.B.t0), T + 1, 1000): self.salida.append(('anular', x))
            self.cortar('cambio del libro tardío')

    def sanas(self) -> list:
        """Conexiones que enlazan sin hueco y han hablado en los últimos MUDA_S segundos."""
        h = time.time(); return [c for c in self.con if c['con'] and c['u0'] is not None and c['u0'] <= self.u_frente and h - c['ult'] < MUDA_S]

    def continuas(self) -> bool:
        """¿Queda alguna conexión que enlace sin hueco con lo último recibido?"""
        return any(c['con'] and c['u0'] is not None and c['u0'] <= self.u_frente for c in self.con)

    def meter_libro(self, c: dict, d: dict, r: int) -> None:
        t, u = int(d['T']), int(d['u'])
        if self.B is None:
            if t < self.ult_T or not (self.trades_sanos() or self.trades_fuente is None): return           # la serie nueva nunca reescribe segundos ya cerrados
            self.u_frente = u; self.u_hecho = u - 1; self.sucio = False; self.deuda = 0; self.nuevo_constructor(t)
        if c['u0'] is None: c['u0'] = u
        c['t'] = max(c['t'], t); c['ult'] = time.time(); bit = 1 << c['k']
        if c['u0'] <= self.u_frente:                                                                       # esta conexión enlaza: adelanta la marca de agua
            if u > self.u_frente: self.u_frente = u
            if t > self.wm_libro: self.wm_libro = t
        x = self.pl.get(u)
        if x is not None: self.repetidos += 1; x[6] |= bit; return
        if u <= self.u_hecho and (not self.vistos or u < self.vistos[0][0] or any(u in v[1] for v in self.vistos)): self.repetidos += 1; return
        self.tardio(t, True)                                                                               # inédito y con su segundo ya cerrado
        if self.B is None: return
        self.pl[u] = [t, u, float(d['b']), float(d['B']), float(d['a']), float(d['A']), bit]; self.desf.append(r - t); self.n_libro_s += 1; self.min['libro'] += 1

    async def libro_a(self) -> None: await self.libro(0)

    async def libro_b(self) -> None:
        try: await asyncio.wait_for(self.parar.wait(), timeout=1)                                          # el desfase de 12 h lo pone la renovación prevista
        except asyncio.TimeoutError: pass
        await self.libro(1)

    async def libro(self, k: int) -> None:
        espera = 1.0; i = k; c = self.con[k]; otra = self.con[1 - k]
        while not self.parar.is_set():
            url = URLS_LIBRO[i % len(URLS_LIBRO)]
            try:
                async with connect(url, open_timeout=10, ping_interval=20, ping_timeout=20, close_timeout=2, max_size=2 ** 20, max_queue=4096) as ws:
                    log.info('libro %d conectado: %s', k + 1, url); c.update(con=True, u0=None, t=-1, url=url, desde=time.time())
                    while not self.parar.is_set():
                        try: m = await asyncio.wait_for(ws.recv(), timeout=SILENCIO_LIBRO_S)
                        except asyncio.TimeoutError: raise Silencio(f'libro sin mensajes {SILENCIO_LIBRO_S} s')
                        espera = 1.0; self.libro_ult_msg = time.time(); self.meter_libro(c, json.loads(m), ahora_ms())
                        if k and time.time() - c['desde'] > RELEVO_S and abs(c['desde'] - otra['desde']) < RELEVO_S / 2 and otra in self.sanas(): raise Silencio('renovación prevista: así las dos conexiones no caducan juntas')
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self.parar.is_set(): break
                log.warning('libro %d desconectado (%s: %s); reintento en %.0f s', k + 1, type(e).__name__, e, espera)
            c.update(con=False, u0=None, cortes=c['cortes'] + 1)
            if not self.parar.is_set():
                if self.B is not None and not self.continuas(): self.cortar('sin ninguna conexión continua del libro')
                i += 1
                try: await asyncio.wait_for(self.parar.wait(), timeout=espera)
                except asyncio.TimeoutError: pass
                espera = min(espera * 2, 30.0)

    # ------------------------------------------------------------------ trades
    def _rest(self, desde: int | None, limite: int = 1000) -> list:
        p = {'symbol': 'BTCUSDT', 'limit': limite}
        if desde is not None: p['fromId'] = desde
        if self._sesion is None: self._sesion = requests.Session()                                       # conexión persistente (≈ 0,3 s frente a ≈ 1 s)
        try:
            r = self._sesion.get(REST_AGG, params=p, timeout=8); r.raise_for_status(); return r.json()
        except Exception:
            self._sesion.close(); self._sesion = None; raise

    async def rellenar(self, hasta: int) -> bool:
        """Pide por REST los aggTrades de ids ult_a + 1 … hasta (en orden) antes de seguir con el WS."""
        falta = hasta - self.ult_a
        if falta > MAX_RELLENO: log.warning('hueco de trades de %d ids: demasiado para rellenar', falta); return False
        while self.ult_a < hasta:
            antes = self.ult_a; lote = await asyncio.to_thread(self._rest, self.ult_a + 1)
            if not lote: return False
            for x in lote:
                if x['a'] > hasta: break
                if x['a'] > self.ult_a + 1: log.warning('relleno REST: faltan ids %d-%d', self.ult_a + 1, x['a'] - 1); return False
                self.meter_trade(int(x['a']), int(x['T']), float(x['q']), bool(x['m']))
            self.rellenos += 1; self.n_trades_rest += len(lote)
            if self.ult_a == antes: log.warning('relleno REST sin avance en el id %d', antes); return False
        log.info('relleno REST de %d aggTrades (ids hasta %d)', falta, hasta); return True

    async def trades_ws(self, url: str) -> None:
        async with connect(url, open_timeout=10, ping_interval=20, ping_timeout=20, close_timeout=2, max_size=2 ** 20, max_queue=4096) as ws:
            log.info('trades: conectado %s (espero el primer aggTrade %d s)', url, PRIMER_TRADE_S); primero = True; t_con = time.time()
            while not self.parar.is_set():
                try: m = await asyncio.wait_for(ws.recv(), timeout=SILENCIO_TRADES_S)
                except asyncio.TimeoutError: raise Silencio(f'conexión de trades sin mensajes {SILENCIO_TRADES_S} s')
                d = json.loads(m); d = d.get('data', d); ahora = time.time()
                if d.get('e') != 'aggTrade':
                    if primero and ahora - t_con > PRIMER_TRADE_S: raise Silencio('sin aggTrades por WS')
                    if not primero and ahora - self.trades_ult_agg > SIN_AGG_S: raise Silencio(f'sin aggTrades {SIN_AGG_S} s')
                    if not primero and d.get('E'): self.trades_E = max(self.trades_E, int(d['E'])); self.trades_ult_msg = ahora; self.trades_sano_hasta = ahora + SILENCIO_TRADES_S
                    continue
                a = int(d['a'])
                if primero:
                    primero = False; self._ws_entrego = True; self.trades_fuente = 'WS'; self.trades_url = url; log.info('trades: llegan por WS (%s)', url)
                if self.ult_a is not None and a > self.ult_a + 1:
                    self.trades_sano_hasta = 0.0                                                           # no cerrar hasta rellenar
                    if not await self.rellenar(a - 1): self.cortar('hueco de trades sin relleno'); self.ult_a = a - 1
                self.meter_trade(a, int(d['T']), float(d['q']), bool(d['m'])); self.trades_E = max(self.trades_E, int(d['E']))
                self.trades_ult_msg = self.trades_ult_agg = ahora; self.trades_sano_hasta = ahora + SILENCIO_TRADES_S

    async def trades_rest(self, hasta_s: float) -> None:
        """Respaldo: sondeo REST cada REST_CADA_S. Tras una respuesta incompleta (< 1000), todos los aggTrades de tiempo < (hora de Binance al
        pedir − 500 ms) ya llegaron: esa es la marca de agua (estimada con el desfase del libro)."""
        self.trades_fuente = 'REST'; log.warning('trades: modo REST (%s)', 'fijo' if hasta_s - time.time() > 10 ** 6 else f'{REST_MODO_S} s')
        while not self.parar.is_set() and time.time() < hasta_s:
            t_envio = ahora_ms()
            try:
                if self.ult_a is None:                                                                   # arranque: desde el último aggTrade
                    ult = await asyncio.to_thread(self._rest, None, 1)
                    if ult: self.ult_a = int(ult[-1]['a']) - 1
                    lote = None
                else:
                    lote = await asyncio.to_thread(self._rest, self.ult_a + 1)
            except Exception as e:
                log.warning('trades REST falló: %s', e); lote = None
            if lote is not None:
                for x in lote:
                    if int(x['a']) > self.ult_a + 1: self.cortar('hueco de trades por REST')
                    self.meter_trade(int(x['a']), int(x['T']), float(x['q']), bool(x['m']))
                self.n_trades_rest += len(lote); self.trades_sano_hasta = time.time() + 3 * REST_CADA_S
                if len(lote) < 1000 and self.desf: self.wm_trade = max(self.wm_trade, int(t_envio - self.desf_p05 - 500))
                if len(lote) >= 1000: continue
            try: await asyncio.wait_for(self.parar.wait(), timeout=REST_CADA_S)
            except asyncio.TimeoutError: pass

    async def trades(self) -> None:
        """WS (con relleno REST de los huecos de ids); si dos rondas seguidas de WS no entregan ningún aggTrade → REST durante REST_MODO_S."""
        espera = 1.0; fallos = 0
        while not self.parar.is_set():
            if self.modo_trades == 'rest':
                await self.trades_rest(time.time() + 10 ** 9); continue
            entrego = False
            for url in URLS_TRADES:
                self._ws_entrego = False
                try:
                    await self.trades_ws(url)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    if self.parar.is_set(): return
                    log.warning('trades WS %s: %s: %s', url, type(e).__name__, e)
                self.trades_sano_hasta = 0.0
                if self._ws_entrego: entrego = True; break                                               # funcionaba: reconectar
            if self.parar.is_set(): return
            if entrego: fallos = 0
            else: fallos += 1
            if fallos >= 2:
                fallos = 0; espera = 1.0; await self.trades_rest(time.time() + REST_MODO_S); self.trades_fuente = None; continue
            try: await asyncio.wait_for(self.parar.wait(), timeout=espera)
            except asyncio.TimeoutError: pass
            espera = 1.0 if entrego else min(espera * 2, 30.0)

    # ------------------------------------------------------------------ cierre de cada segundo
    async def cerrador(self) -> None:
        while not self.parar.is_set():
            try: await asyncio.wait_for(self.parar.wait(), timeout=0.02)
            except asyncio.TimeoutError: pass
            if self.parar.is_set(): break
            B = self.B
            if B is None or not any(c['con'] for c in self.con): continue
            if self.trades_sanos(): self.trades_caidos_desde = None
            elif self.trades_caidos_desde is None: self.trades_caidos_desde = time.time()
            elif time.time() - self.trades_caidos_desde > TRADES_CAIDOS_S:
                self.cortar(f'trades caídos {TRADES_CAIDOS_S} s'); self.trades_caidos_desde = time.time(); continue
            for _ in range(5):                                                                           # como mucho 5 s por vuelta (ponerse al día)
                T = B.t0 + B.g * 1000; ahora = ahora_ms(); base = T + self.desf_p50
                self.retraso_cierre_ms = int(ahora - base)
                sanas = self.sanas(); libro_ok = bool(sanas) and all(c['t'] >= T + GRACIA_MS for c in sanas)   # todas las conexiones sanas pasaron T
                ws_vivo = self.trades_fuente == 'WS' and self.trades_sanos()
                trades_ok = (self.wm_trade >= T or (ws_vivo and self.trades_E >= T + ESPERA_TRADES_MS)
                             or (ws_vivo and time.time() - self.trades_ult_msg < VIVO_TRADES_S and ahora >= base + ESPERA_TRADES_MS))
                if not (libro_ok and trades_ok): break
                L = sorted(x for x in self.pl.values() if x[0] < T); n = bisect.bisect_left(self.pt, (T,)); tr = self.pt[:n]; del self.pt[:n]
                for x in L: B.libro(x[0], x[2], x[3], x[4], x[5]); del self.pl[x[1]]
                dos = len(sanas) == 2 and bool(L) and all(c['u0'] <= min(x[1] for x in L) for c in sanas); una = sum(x[6] != 3 for x in L) if dos else None; self.solo_una += una or 0
                if L: ids = {x[1] for x in L}; self.u_hecho = max(self.u_hecho, max(ids)); self.vistos.append((min(ids), ids))
                A = self.R.segundo(T, [x[:6] for x in L], tr); f = B.cerrar(T); self.ult_T = T; f['tramos'] = A; f['n_libro'] = len(L); f['n_trades'] = n; f['n_solo_una'] = una; f['ok'] = not self.sucio and self.deuda <= 0; self.sucio = False; self.deuda = max(0, self.deuda - n); self.salida.append(('fila', f))

    async def escritor(self) -> None:
        while True:
            if not self.salida:
                if self.fin_cola.is_set(): return                                                     # solo tras encolar lo último (correr)
                await asyncio.sleep(0.01); continue
            lote = [self.salida[i] for i in range(min(len(self.salida), 200))]
            try:
                await asyncio.to_thread(self.db.escribir, lote)
            except Exception as e:
                self.errores_db += 1; log.error('SQLite: %s: %s (reintento en 2 s; %d en cola)', type(e).__name__, e, len(self.salida))
                if self.fin_cola.is_set() and self.errores_db > 5: log.error('SQLite: se pierden %d elementos al parar', len(self.salida)); return
                await asyncio.sleep(2.0); continue
            fin = ahora_ms()
            for _ in lote: self.salida.popleft()
            for it in lote:
                if it[0] == 'fila':
                    f = it[1]; self.filas += 1; self.min['filas'] += 1; self.ultimo_t_ms = f['t_ms']
                    self.lat.append(fin - f['t_ms']); self.lat_bin.append(fin - self.desf_p05 - f['t_ms'])

    # ------------------------------------------------------------------ latido, registro por minuto y parada
    def escribir_latido(self, parado: bool = False) -> None:
        B = self.B; libro = any(c['con'] for c in self.con)
        e = {'version': VERSION, 'pid': os.getpid(), 'inicio': datetime.fromtimestamp(self.inicio, tz=timezone.utc).isoformat(timespec='seconds'),
             'actualizado_ms': ahora_ms(), 'parado': parado, 'ultimo_t_ms': self.ultimo_t_ms,
             'conectado': bool(libro and self.trades_sanos()), 'conectado_libro': libro, 'conexiones_libro': [{'activa': c['con'], 'cortes': c['cortes']} for c in self.con], 'repetidos_libro': self.repetidos, 'solo_por_una': self.solo_una, 'tardios': self.tardios, 'errores_internos': self.errores_internos,
             'conectado_trades': self.trades_sanos(), 'trades_fuente': self.trades_fuente, 'eventos_por_s': self.eventos_por_s,
             'trades_por_s': self.trades_por_s, 'filas_escritas': self.filas, 'cola_db': len(self.salida), 'retraso_bucle_ms': self.retraso_bucle_ms,
             'lat_insert_ms_p50': cuantil(list(self.lat_bin)[-60:], .5, None), 'lat_insert_ms_p95': cuantil(list(self.lat_bin)[-60:], .95, None),
             'desfase_reloj_ms_p50': self.desf_p50, 'reinicios': self.reinicios, 'retraso_cierre_ms': self.retraso_cierre_ms,
             'rellenos_rest': self.rellenos, 'trades_por_rest': self.n_trades_rest, 'errores_db': self.errores_db,
             'constructor': B.contadores() if B is not None else None, 't0_ms': B.t0 if B is not None else None,
             'fuentes': {'libro': [c['url'] for c in self.con], 'trades': self.trades_url}}
        tmp = LATIDO + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh: json.dump(e, fh, ensure_ascii=False)
        os.replace(tmp, LATIDO)

    async def latido(self) -> None:
        ult_min = time.time()
        while not self.parar.is_set():
            try: await asyncio.wait_for(self.parar.wait(), timeout=1.0)
            except asyncio.TimeoutError: pass
            self.eventos_por_s, self.n_libro_s = self.n_libro_s, 0; self.trades_por_s, self.n_trades_s = self.n_trades_s, 0
            if self.desf: xs = list(self.desf); self.desf_p05 = cuantil(xs, .05); self.desf_p50 = cuantil(xs, .5)
            if any(c['con'] for c in self.con) and time.time() - self.libro_ult_msg > SILENCIO_LIBRO_S: log.warning('libro mudo')
            try: self.escribir_latido()
            except Exception as e: log.warning('latido: %s', e)
            if os.path.exists(PARAR):
                try: os.remove(PARAR)
                except OSError: pass
                log.info('fichero de parada encontrado: parando'); self.parar.set()
            if self.minutos and time.time() - self.inicio >= self.minutos * 60: log.info('--minutos cumplido: parando'); self.parar.set()
            if time.time() - ult_min >= 60:
                ult_min = time.time(); L = list(self.lat_bin)[-60:]
                log.info('minuto: filas %d, libro %d ev, trades %d (%s), latencia insert p50 %s / p95 %s ms (hora Binance), desfase reloj %.0f ms, '
                         'reinicios %d, cola %d, retraso máx. del bucle %.0f ms, constructor %s', self.min['filas'], self.min['libro'],
                         self.min['trades'], self.trades_fuente, cuantil(L, .5, None), cuantil(L, .95, None), self.desf_p50, self.reinicios,
                         len(self.salida), self.retraso_min_ms, self.B.contadores() if self.B else None)
                self.min = {'filas': 0, 'libro': 0, 'trades': 0}; self.retraso_min_ms = 0.0

    async def vigia_bucle(self) -> None:
        """Retraso del bucle de eventos (si algo lo bloquea, el WS se atrasa): máximo del último segundo y del minuto."""
        mx = 0.0; t1 = time.perf_counter()
        while not self.parar.is_set():
            a = time.perf_counter(); await asyncio.sleep(0.05); r = (time.perf_counter() - a - 0.05) * 1000; mx = max(mx, r)
            if time.perf_counter() - t1 >= 1.0: self.retraso_bucle_ms = round(mx, 1); self.retraso_min_ms = max(self.retraso_min_ms, mx); mx = 0.0; t1 = time.perf_counter()

    async def vigilado(self, fn) -> None:
        """Corre una tarea; si falla por un error inesperado lo registra con la traza y la relanza a los 2 s (no muere en silencio)."""
        while not self.parar.is_set():
            try:
                await fn(); return
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception('la tarea %s falló; se relanza en 2 s', fn.__name__); self.errores_internos += 1
                if fn.__name__ == 'cerrador': self.cortar('error interno al cerrar un segundo')             # la serie empieza limpia, sin datos a medias
                try: await asyncio.wait_for(self.parar.wait(), timeout=2.0)
                except asyncio.TimeoutError: pass

    async def correr(self) -> None:
        try:
            n = await asyncio.to_thread(self.db.limpiar_anteriores)
            log.info('arranque pid %d (trades: %s); filas anteriores con válido pendiente marcadas no válidas: %d', os.getpid(), self.modo_trades, n)
        except Exception as e:
            log.error('arranque pid %d: SQLite no disponible (%s); el escritor reintentará', os.getpid(), e)
        tareas = [asyncio.create_task(self.vigilado(c), name=c.__name__) for c in (self.libro_a, self.libro_b, self.trades, self.cerrador, self.latido, self.vigia_bucle)]
        escritor = asyncio.create_task(self.escritor(), name='escritor')
        await self.parar.wait()
        log.info('parando: cierro las fuentes y vacío la cola de escritura')
        for t in tareas: t.cancel()
        await asyncio.gather(*tareas, return_exceptions=True)
        if self.B is not None: self.salida.append(('invalidar', [t for _, t in self.B.pendientes()]))
        self.fin_cola.set()
        try: await asyncio.wait_for(escritor, timeout=20)
        except asyncio.TimeoutError: log.error('la cola de escritura no se vació (%d)', len(self.salida))
        self.trades_sano_hasta = 0.0; [c.update(con=False) for c in self.con]; self.escribir_latido(parado=True); self.db.cerrar()
        log.info('parado limpio: %d filas escritas, %d reinicios', self.filas, self.reinicios)


def otro_vivo() -> int | None:
    """pid de otro grabador con latido de < 5 s (no se arrancan dos)."""
    try:
        e = json.load(open(LATIDO, encoding='utf-8'))
        if not e.get('parado') and e.get('pid') != os.getpid() and ahora_ms() - int(e.get('actualizado_ms', 0)) < 5000: return int(e['pid'])
    except Exception: pass
    return None


def bloqueo_unico():
    """Bloqueo exclusivo de Windows sobre un archivo: dura lo que dure el proceso, aunque muera."""
    import msvcrt
    f = open(DIR + '/grabador.lock', 'a+')
    try: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); return f
    except OSError: f.close(); return None


def main() -> None:
    ap = argparse.ArgumentParser(description='Grabador BTCUSDT con detalle de 100 ms → SQLite (un archivo por día)')
    ap.add_argument('--minutos', type=float, default=None, help='parar solo tras N minutos (pruebas)')
    ap.add_argument('--trades', choices=('auto', 'rest'), default='auto', help="auto = WS con relleno y respaldo REST; rest = solo sondeo REST")
    ap.add_argument('--resumen', action='store_true', help='enseña la cobertura por día y termina'); ap.add_argument('--datos', default=None, help='carpeta de salida (por defecto, datos\\ junto al programa)')
    a = ap.parse_args()
    if a.datos: poner_carpeta(os.path.abspath(a.datos))
    if a.resumen: resumen(); return
    os.makedirs(DIR, exist_ok=True); os.makedirs(os.path.dirname(LOG), exist_ok=True)
    h = logging.handlers.RotatingFileHandler(LOG, maxBytes=5 * 2 ** 20, backupCount=3, encoding='utf-8')
    h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s')); log.addHandler(h); log.setLevel(logging.INFO)
    if sys.stderr is not None and sys.stderr.isatty(): log.addHandler(logging.StreamHandler())
    otro = otro_vivo()
    if otro: log.error('ya hay un grabador vivo (pid %d): no arranco', otro); raise SystemExit(3)
    candado = bloqueo_unico()
    if candado is None: log.error('otro grabador usa esta carpeta: no arranco'); raise SystemExit(3)
    if os.path.exists(PARAR): os.remove(PARAR)
    g = Grabador(a.minutos, a.trades); no_suspender(True)

    async def principal():
        loop = asyncio.get_running_loop()
        def al_recibir(signum, _frame): log.info('señal %s: parando', signum); loop.call_soon_threadsafe(g.parar.set)
        for s in ('SIGINT', 'SIGTERM', 'SIGBREAK'):
            if hasattr(signal, s):
                try: signal.signal(getattr(signal, s), al_recibir)
                except (ValueError, OSError): pass
        await g.correr()

    try: asyncio.run(principal())
    finally: no_suspender(False)


if __name__ == '__main__':
    main()
