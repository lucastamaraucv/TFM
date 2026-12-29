"""Base MySQL NUEVA `btc_cloud` (plan PLAN_AUTONOMO_E20_AOC_CLOUD.md, fase 0). NUNCA toca otras bases (interfa, interfa2, ...).
Klines de Binance (API publica /api/v3/klines; respaldo data-api.binance.vision), carga incremental e idempotente (UPSERT),
tiempos en ms UTC, control de limites de la API y registro de cada descarga (rango, filas, sha256) en `descargas`.
La clave de MySQL se lee de la variable de entorno MYSQL_PWD (no se escribe en el codigo).
Uso:  python btc_cloud_datos.py descargar [SIMBOLO=BTCUSDT] [INTERVALO=1h] [DESDE=2017-08-01]
      python btc_cloud_datos.py resumen   [SIMBOLO=BTCUSDT] [INTERVALO=1h]
"""
import hashlib, os, sys, time
from datetime import datetime, timezone

AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import recursos
import requests                                               # mysql.connector se importa en conectar(): pg_btc_cloud.py reutiliza pedir() sin MySQL

BD = 'btc_cloud'
FUENTES = ['https://api.binance.com/api/v3/klines', 'https://data-api.binance.vision/api/v3/klines']
PASO_MS = {'5m': 300_000, '1h': 3_600_000, '2h': 7_200_000, '1d': 86_400_000}
DDL = [
    f"CREATE DATABASE IF NOT EXISTS {BD} CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci",
    f"""CREATE TABLE IF NOT EXISTS {BD}.ohlcv (
        simbolo VARCHAR(16) NOT NULL, intervalo VARCHAR(4) NOT NULL, open_time_ms BIGINT NOT NULL,
        open DECIMAL(24,8) NOT NULL, high DECIMAL(24,8) NOT NULL, low DECIMAL(24,8) NOT NULL, close DECIMAL(24,8) NOT NULL,
        volume DECIMAL(28,8) NOT NULL, quote_volume DECIMAL(28,8) NOT NULL, n_trades BIGINT NOT NULL,
        taker_buy_base DECIMAL(28,8) NOT NULL, taker_buy_quote DECIMAL(28,8) NOT NULL, close_time_ms BIGINT NOT NULL,
        id_descarga INT NOT NULL,
        PRIMARY KEY (simbolo, intervalo, open_time_ms)) ENGINE=InnoDB""",
    f"""CREATE TABLE IF NOT EXISTS {BD}.descargas (
        id INT AUTO_INCREMENT PRIMARY KEY, simbolo VARCHAR(16) NOT NULL, intervalo VARCHAR(4) NOT NULL,
        fuente VARCHAR(128) NOT NULL, desde_ms BIGINT, hasta_ms BIGINT, n_filas INT, sha256 CHAR(64),
        utc_inicio VARCHAR(32) NOT NULL, utc_fin VARCHAR(32), estado VARCHAR(16) NOT NULL) ENGINE=InnoDB""",
]
COLS = 'simbolo, intervalo, open_time_ms, open, high, low, close, volume, quote_volume, n_trades, taker_buy_base, taker_buy_quote, close_time_ms, id_descarga'
UPSERT = (f"INSERT INTO {BD}.ohlcv ({COLS}) VALUES ({', '.join(['%s'] * 14)}) ON DUPLICATE KEY UPDATE "
          + ', '.join(f'{c}=VALUES({c})' for c in COLS.split(', ')[3:]))


def conectar():
    import mysql.connector
    return mysql.connector.connect(host='127.0.0.1', user='root', password=os.environ['MYSQL_PWD'])


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def pedir(params, intentos=6):
    """GET con respaldo de fuente y respeto de 429/418 (Retry-After)."""
    for k in range(intentos):
        url = FUENTES[k % len(FUENTES)]
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code in (418, 429):
                time.sleep(int(r.headers.get('Retry-After', 60))); continue
            r.raise_for_status()
            peso = int(r.headers.get('x-mbx-used-weight-1m', 0))
            if peso > 900: time.sleep(30)                     # limite 6000/min en la API actual; margen amplio
            return r.json(), url
        except requests.RequestException as e:
            print('reintento', k + 1, url, type(e).__name__, flush=True); time.sleep(5 * (k + 1))
    raise RuntimeError('API de Binance no disponible')


def descargar(simbolo='BTCUSDT', intervalo='1h', desde='2017-08-01'):
    recursos.limitar(); paso = PASO_MS[intervalo]
    cn = conectar(); cur = cn.cursor()
    for q in DDL: cur.execute(q)
    cur.execute(f"SELECT MAX(open_time_ms) FROM {BD}.ohlcv WHERE simbolo=%s AND intervalo=%s", (simbolo, intervalo)); ult = cur.fetchone()[0]
    ini = int(ult) + paso if ult is not None else int(datetime.fromisoformat(desde).replace(tzinfo=timezone.utc).timestamp() * 1000)
    cur.execute(f"INSERT INTO {BD}.descargas (simbolo, intervalo, fuente, desde_ms, utc_inicio, estado) VALUES (%s,%s,%s,%s,%s,'en_curso')",
                (simbolo, intervalo, FUENTES[0], ini, utc())); cn.commit(); idd = cur.lastrowid
    h = hashlib.sha256(); n = 0; primero = ultimo = None; fuente = FUENTES[0]
    while True:
        ahora = int(time.time() * 1000)
        datos, fuente = pedir({'symbol': simbolo, 'interval': intervalo, 'startTime': ini, 'limit': 1000})
        filas = [k for k in datos if int(k[6]) < ahora]       # solo velas CERRADAS
        if not filas: break
        reg = []
        for k in filas:
            reg.append((simbolo, intervalo, int(k[0]), k[1], k[2], k[3], k[4], k[5], k[7], int(k[8]), k[9], k[10], int(k[6]), idd))
            h.update(('|'.join(str(x) for x in k[:11]) + '\n').encode())
        cur.executemany(UPSERT, reg); cn.commit(); n += len(reg)
        primero = primero if primero is not None else int(filas[0][0]); ultimo = int(filas[-1][0])
        ini = ultimo + paso
        if len(datos) < 1000: break
        time.sleep(0.25)
    cur.execute(f"UPDATE {BD}.descargas SET fuente=%s, desde_ms=%s, hasta_ms=%s, n_filas=%s, sha256=%s, utc_fin=%s, estado='ok' WHERE id=%s",
                (fuente, primero, ultimo, n, h.hexdigest(), utc(), idd)); cn.commit()
    print(f'descarga {idd}: {simbolo} {intervalo} filas={n} rango_ms=[{primero}, {ultimo}] sha256={h.hexdigest()[:16]} RAM={recursos.ram_mb():.0f} MB', flush=True)
    cn.close()


def resumen(simbolo='BTCUSDT', intervalo='1h'):
    cn = conectar(); cur = cn.cursor(); paso = PASO_MS[intervalo]
    cur.execute(f"SELECT COUNT(*), MIN(open_time_ms), MAX(open_time_ms) FROM {BD}.ohlcv WHERE simbolo=%s AND intervalo=%s", (simbolo, intervalo))
    n, a, b = cur.fetchone()
    cur.execute(f"SELECT open_time_ms FROM {BD}.ohlcv WHERE simbolo=%s AND intervalo=%s ORDER BY open_time_ms", (simbolo, intervalo))
    t = [r[0] for r in cur.fetchall()]; huecos = [(t[i], t[i + 1]) for i in range(len(t) - 1) if t[i + 1] - t[i] != paso]
    f = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(timespec='minutes')
    print(f'{simbolo} {intervalo}: {n} velas, {f(a)} -> {f(b)}, huecos={len(huecos)}')
    for x, y in huecos[:40]: print('  hueco', f(x), '->', f(y), f'({(y - x) // paso - 1} velas faltan)')
    cur.execute(f"SELECT id, desde_ms, hasta_ms, n_filas, sha256, utc_fin, estado FROM {BD}.descargas WHERE simbolo=%s AND intervalo=%s ORDER BY id", (simbolo, intervalo))
    for r in cur.fetchall(): print('  descarga', r)
    cn.close()


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    {'descargar': descargar, 'resumen': resumen}[a[0]](*a[1:])
