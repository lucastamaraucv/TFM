"""Lector de los rasgos de 1 s desde PostgreSQL para TIA-LIF-MS 1 s (agente A1 de plans/PLAN_TIALIFMS_1S_VIVO.md, 2026-10-21).
- Entrenamiento: btc_cloud.fut_rasgos_1s (fuente 'fase0_2023', cargada por cargar_rasgos_1s_pg.py desde el panel de la Fase 0).
- En vivo: btc_cloud.vivo_fut_rasgos_1s (fuente 'vivo', la escribe el grabador de 1 s; d1/valido1 se completan al segundo siguiente).
Lectura RÁPIDA: COPY (SELECT …) TO STDOUT en formato BINARIO con COALESCE (NULL → NaN / false), así cada fila mide lo mismo y se convierte con
un único np.frombuffer (sin pasar por Python fila a fila). Un día = una consulta por rango de la clave primaria (fuente, t_ms).
Conexión: variables libpq (PGHOST = 127.0.0.1, PGPORT = 5432, PGUSER = root, PGPASSWORD, PGDATABASE = btc_cloud); nunca credenciales en código.

API
  RASGOS = ['r1','r5','r30','vol60','obi','dmic','tfi','ask_rel','spr','pe60']      (orden de las columnas de X)
  dias(fuente='fase0_2023') -> list[str]                                               días 'AAAA-MM-DD' cargados, en orden
  cargar(dias=None, fuente='fase0_2023') -> dict                                       todos los días si dias es None
      t_ms int64[n] (segundo g, UTC ms, creciente) · dia int32[n] (índice en 'dias') · dias list[str] · X float32[n,10] (RASGOS) ·
      d1, d5 float32[n] (cambio del medio en semiticks; NaN = NULL) · valido1, valido5 bool[n] · mid float64[n] · rasgos list[str]
  ventana_vivo(T, fuente='vivo', hasta_ms=None) -> dict                                 últimos ≤ T segundos CONTIGUOS (paso de 1000 ms)
      mismas claves que cargar (sin dia/dias) + 'completa' (bool: hay T segundos seguidos) + 'n'
"""
from __future__ import annotations

import io
import os
import struct
from datetime import datetime, timezone

import numpy as np

RASGOS = ['r1', 'r5', 'r30', 'vol60', 'obi', 'dmic', 'tfi', 'ask_rel', 'spr', 'pe60']
TABLA = 'btc_cloud.fut_rasgos_1s'; TABLA_VIVO = 'btc_cloud.vivo_fut_rasgos_1s'; DIA_MS = 86_400_000
_FIRMA = b'PGCOPY\n\xff\r\n\x00'
# columnas leídas, su tipo binario de PG (big endian) y el COALESCE que garantiza longitud fija
_CAMPOS = ([('t_ms', '>i8', 't_ms')] + [(r, '>f4', f"coalesce({r}, 'NaN'::real)") for r in RASGOS]
           + [('d1', '>f4', "coalesce(d1, 'NaN'::real)"), ('d5', '>f4', "coalesce(d5, 'NaN'::real)"),
              ('valido1', 'u1', 'coalesce(valido1, false)'), ('valido5', 'u1', 'coalesce(valido5, false)'),
              ('mid', '>f8', "coalesce(mid, 'NaN'::float8)")])
_DTYPE = np.dtype([('nf', '>i2')] + [x for (c, t, _) in _CAMPOS for x in ((f'l_{c}', '>i4'), (c, t))])
_SELECT = ', '.join(e for (_, _, e) in _CAMPOS)
_cn_vivo = None


def conectar():
    """Conexión en autocommit (sin transacciones abiertas): cada consulta ve lo último que se escribió."""
    import psycopg2
    cn = psycopg2.connect(host=os.environ.get('PGHOST', '127.0.0.1'), port=int(os.environ.get('PGPORT', '5432')), user=os.environ.get('PGUSER', 'root'),
                          password=os.environ.get('PGPASSWORD'), dbname=os.environ.get('PGDATABASE', 'btc_cloud'))
    cn.autocommit = True
    return cn


def _copiar(cur, sql: str, args) -> np.ndarray:
    """COPY (sql) TO STDOUT binario → array estructurado (una fila por registro); comprueba firma, número y longitud de los campos."""
    buf = io.BytesIO(); cur.copy_expert(f'COPY ({cur.mogrify(sql, args).decode()}) TO STDOUT WITH (FORMAT binary)', buf); b = buf.getbuffer()
    assert bytes(b[:11]) == _FIRMA, 'COPY binario: firma inesperada'
    ext = struct.unpack('>i', b[15:19])[0]; ini = 19 + ext; fin = len(b) - 2
    assert struct.unpack('>h', b[fin:])[0] == -1 and (fin - ini) % _DTYPE.itemsize == 0, 'COPY binario: tamaño inesperado'
    a = np.frombuffer(b[ini:fin], dtype=_DTYPE)
    if len(a):
        assert (a['nf'] == len(_CAMPOS)).all(), 'COPY binario: número de campos'
        for c, t, _ in _CAMPOS: assert (a[f'l_{c}'] == np.dtype(t).itemsize).all(), f'COPY binario: longitud de {c}'
    return a


def _rellenar(sal: dict, a: np.ndarray, i: int) -> None:
    """Copia las filas de `a` a las salidas desde la posición i (convierte de big endian al orden nativo)."""
    j = i + len(a); sal['t_ms'][i:j] = a['t_ms']; sal['mid'][i:j] = a['mid']
    for k, r in enumerate(RASGOS): sal['X'][i:j, k] = a[r]
    for c in ('d1', 'd5'): sal[c][i:j] = a[c]
    for c in ('valido1', 'valido5'): sal[c][i:j] = a[c].astype(bool)


def _vacias(n: int) -> dict:
    return {'t_ms': np.empty(n, np.int64), 'X': np.empty((n, len(RASGOS)), np.float32), 'd1': np.empty(n, np.float32), 'd5': np.empty(n, np.float32),
            'valido1': np.empty(n, bool), 'valido5': np.empty(n, bool), 'mid': np.empty(n, np.float64)}


def _t0(dd: str) -> int:
    return int(datetime.fromisoformat(str(dd)).replace(tzinfo=timezone.utc).timestamp() * 1000)


def dias(fuente: str = 'fase0_2023', cn=None) -> list[str]:
    """Días cargados de la fuente, en orden. Salto por el índice (fuente, t_ms): una búsqueda por día, sin recorrer la tabla."""
    propia = cn is None; cn = cn or conectar()
    try:
        cur = cn.cursor()
        cur.execute(f"""WITH RECURSIVE s(t) AS (
                          SELECT min(t_ms) FROM {TABLA} WHERE fuente = %(f)s
                          UNION ALL
                          SELECT (SELECT min(t_ms) FROM {TABLA} WHERE fuente = %(f)s AND t_ms > s.t - s.t %% {DIA_MS} + {DIA_MS}) FROM s WHERE s.t IS NOT NULL)
                        SELECT DISTINCT r.dia FROM s JOIN {TABLA} r ON r.fuente = %(f)s AND r.t_ms = s.t WHERE r.dia IS NOT NULL ORDER BY 1""", {'f': fuente})
        return [str(d) for (d,) in cur.fetchall()]
    finally:
        if propia: cn.close()


_listar_dias = dias


def cargar(dias: list[str] | None = None, fuente: str = 'fase0_2023', cn=None, progreso=None) -> dict:
    """Rasgos de los días pedidos (todos si None), ordenados por t_ms. progreso(k, n_dias) opcional tras cada día."""
    propia = cn is None; cn = cn or conectar()
    try:
        lista = sorted(set(map(str, dias))) if dias is not None else _listar_dias(fuente, cn)
        cap = len(lista) * (DIA_MS // 1000 + 1); sal = _vacias(cap); dia = np.empty(cap, np.int32); i = 0; cur = cn.cursor()
        cur.execute("SET work_mem = '64MB'")                                                     # el ORDER BY de un día (≈ 7 MB) sin ir a disco
        sql = f'SELECT {_SELECT} FROM {TABLA} WHERE fuente = %s AND t_ms BETWEEN %s AND %s AND dia = %s ORDER BY t_ms'
        for k, dd in enumerate(lista):
            t0 = _t0(dd); a = _copiar(cur, sql, (fuente, t0, t0 + DIA_MS, dd))
            _rellenar(sal, a, i); dia[i:i + len(a)] = k; i += len(a)
            if progreso: progreso(k + 1, len(lista))
        out = {c: v[:i] for c, v in sal.items()}; out.update(dia=dia[:i], dias=lista, rasgos=list(RASGOS))
        assert (np.diff(out['t_ms']) > 0).all(), 't_ms no es estrictamente creciente'
        return out
    finally:
        if propia: cn.close()


def ventana_vivo(T: int, fuente: str = 'vivo', hasta_ms: int | None = None, cn=None) -> dict:
    """Últimos ≤ T segundos CONTIGUOS (t_ms de 1000 en 1000) de vivo_fut_rasgos_1s, hasta hasta_ms (incluido) si se da; orden creciente.
    Sin `cn` reutiliza una conexión del módulo (se reabre sola si se cae) para no pagar una conexión nueva cada segundo."""
    global _cn_vivo
    sql = f"SELECT {_SELECT} FROM {TABLA_VIVO} WHERE fuente = %s{' AND t_ms <= %s' if hasta_ms is not None else ''} ORDER BY t_ms DESC LIMIT %s"
    args = (fuente, int(hasta_ms), int(T)) if hasta_ms is not None else (fuente, int(T))
    for intento in (0, 1):
        c = cn
        if c is None:
            if _cn_vivo is None or _cn_vivo.closed: _cn_vivo = conectar()
            c = _cn_vivo
        try:
            a = _copiar(c.cursor(), sql, args)[::-1]; break
        except Exception:
            if cn is not None or intento: raise
            try: _cn_vivo.close()
            except Exception: pass
            _cn_vivo = None
    if len(a) > 1:
        corte = np.flatnonzero(np.diff(a['t_ms']) != 1000)
        if len(corte): a = a[corte[-1] + 1:]
    sal = _vacias(len(a)); _rellenar(sal, a, 0); sal.update(rasgos=list(RASGOS), n=len(a), completa=len(a) == int(T))
    return sal
