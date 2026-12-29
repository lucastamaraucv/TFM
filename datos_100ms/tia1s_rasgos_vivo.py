"""Constructor INCREMENTAL de los rasgos de 1 s del libro de futuros (agente A2 de plans/PLAN_TIALIFMS_1S_VIVO.md, 2026-10-21).

Reproduce, segundo a segundo y a partir del flujo de eventos (actualizaciones del mejor nivel + aggTrades), lo MISMO que calcula en bloque
code/web_monitor/libro_artefactos.malla (congelada) y su extensión code/cloud/seg_fase0.malla_ext + mascara (panel de la Fase 0):
- estado en el segundo g (T = t0 + g·1000 ms) = la ÚLTIMA actualización válida (ap > bp, bq > 0, aq > 0, t ≥ t0) de tiempo < T; a igual tiempo
  gana la que llegó después (el orden del fichero en la réplica, el de llegada en vivo);
- X = [r1, d(5), d(30), vol60, obi, dmic, tfi, ask_rel, spr] con las mismas operaciones y el mismo orden de redondeo:
  r1/d(k) = log(medio_g) − log(medio_{g−k});  vol60 = pandas rolling(60, min_periods=60).std() reproducido con su algoritmo en línea (roll_var:
  Welford + Kahan + «valores repetidos», GH#42064);  obi = (bq − aq)/(bq + aq);  dmic = (micro − medio)/TICK;  tfi = Σ q·signo / Σ q de los 50
  ÚLTIMOS trades de tiempo < T (sumas acumuladas como np.cumsum);  ask_rel = log(max(aq / media de aq de las actualizaciones de [T − 5 s, T), 1e−6))
  (sumas por segundo en orden de llegada y acumuladas como np.cumsum);  spr = (ap − bp)/TICK;
- medio, bid, ask, edad (= T − tiempo de la última actualización; None si no hay estado);
- pe60 = caos_vivo.pe_rapida(r1, 4, 60) en línea, sobre r1 redondeado a float32 (como el cargador del panel, code/cloud/cargar_rasgos_1s_pg.py,
  que la calcula sobre la columna r1 float32 del npz);
- objetivos d_h(g) = round((medio(g+h) − medio(g)) / (TICK/2)) en semiticks y válido_h(g) con las reglas r324 de seg_fase0.mascara (g ≥ 120,
  rasgos finitos y edad ≤ 10 s en [g−59, g], medio finito y edad ≤ 10 s en g + h; con `ns`, además g + h < ns). Se entregan al cerrar g + h.
El índice g cuenta desde t0 (el «inicio del día» del panel): en vivo t0 es el primer segundo entero tras arrancar o tras un reinicio, así que los
primeros 120 s nunca son válidos (igual que al principio de cada día del panel).
En vivo, un evento que llega con tiempo < T de un segundo YA cerrado es TARDÍO: actualiza el estado si es el más reciente, pero no entra en las
sumas de ese segundo ni en el TFI ya calculado (se cuenta en `tardios_*`). Prueba de igualdad: code/web_monitor/prueba_tia1s_rasgos.py.
Solo numpy y la biblioteca estándar (sirve en Python 3.13 y en el venv)."""
from __future__ import annotations

import math
from bisect import bisect_left, insort
from collections import deque

import numpy as np

TICK = 0.1; EDAD_MAX_MS = 10_000; G_MIN = 120; VENT = 60; N_TFI = 50; PE_D = 4; PE_W = 60; HS = (1, 5)
NOMBRES = ('r1', 'r5', 'r30', 'vol60', 'obi', 'dmic', 'tfi', 'ask_rel', 'spr')
NAN = float('nan')


class VarMovilPandas:
    """pandas rolling(w, min_periods=w).std(ddof=1) EN LÍNEA (copia de pandas/_libs/window/aggregations.pyx roll_var + add_var/remove_var +
    calc_var y de zsqrt, ventana fija): misma secuencia de operaciones en coma flotante que pandas 2.x sobre la serie desde su primer valor."""

    def __init__(self, w: int = VENT):
        self.w = w; self.vals: deque = deque(); self.i = 0
        self.nobs = 0.0; self.mean = 0.0; self.ssq = 0.0; self.comp_add = 0.0; self.comp_rem = 0.0; self.n_igual = 0; self.prev = NAN

    def _add(self, val: float) -> None:
        if val != val: return
        self.nobs = self.nobs + 1
        if val == self.prev: self.n_igual += 1
        else: self.n_igual = 1
        self.prev = val
        prev_mean = self.mean - self.comp_add; y = val - self.comp_add; t = y - self.mean
        self.comp_add = t + self.mean - y; delta = t
        self.mean = self.mean + delta / self.nobs if self.nobs else 0.0
        self.ssq = self.ssq + (val - prev_mean) * (val - self.mean)

    def _remove(self, val: float) -> None:
        if val == val:
            self.nobs = self.nobs - 1
            if self.nobs:
                prev_mean = self.mean - self.comp_rem; y = val - self.comp_rem; t = y - self.mean
                self.comp_rem = t + self.mean - y; delta = t
                self.mean = self.mean - delta / self.nobs
                self.ssq = self.ssq - (val - prev_mean) * (val - self.mean)
            else:
                self.mean = 0.0; self.ssq = 0.0

    def empujar(self, val: float) -> float:
        """Añade el valor i de la serie y devuelve la desviación de la ventana [i − w + 1, i] (NaN si faltan valores)."""
        if self.i == 0: self.prev = val; self.n_igual = 0
        if len(self.vals) == self.w: self._remove(self.vals.popleft())
        self._add(val); self.vals.append(val); self.i += 1
        if self.nobs >= self.w and self.nobs > 1:
            var = 0.0 if (self.nobs == 1 or self.n_igual >= self.nobs) else self.ssq / (self.nobs - 1.0)
        else:
            return NAN
        return 0.0 if var < 0 else math.sqrt(var)


class PEMovil:
    """caos_vivo.pe_rapida(x, d, w) EN LÍNEA: patrón ordinal de x[i−d+1 … i] (−1 si hay NaN; rangos con la perturbación 1e−15·j de
    `patrones`), entropía normalizada de los patrones de las últimas w posiciones si hay ≥ 0,8·w válidos. La suma recorre los patrones en orden
    creciente de código (= el orden de np.unique en pe_rapida), así que da los mismos bits."""

    def __init__(self, d: int = PE_D, w: int = PE_W):
        self.d = d; self.w = w; self.x: deque = deque(maxlen=d); self.cod: deque = deque(); self.cnt = [0] * (d ** d); self.validos = 0
        self.log_k = math.log(math.factorial(d)); self.pert = [1e-15 * j for j in range(d)]

    def empujar(self, v: float) -> float:
        self.x.append(v); c = -1
        if len(self.x) == self.d and all(u == u for u in self.x):
            W = [u + p for u, p in zip(self.x, self.pert)]; orden = sorted(range(self.d), key=W.__getitem__)     # estable, como argsort (n < 16)
            rango = [0] * self.d
            for r, j in enumerate(orden): rango[j] = r
            c = 0
            for j in range(self.d): c = c * self.d + rango[j]
        if len(self.cod) == self.w:
            v0 = self.cod.popleft()
            if v0 >= 0: self.cnt[v0] -= 1; self.validos -= 1
        self.cod.append(c)
        if c >= 0: self.cnt[c] += 1; self.validos += 1
        t = float(self.validos)
        if t < self.w * 0.8: return NAN
        H = 0.0
        for k, n in enumerate(self.cnt):                                                                  # códigos en orden creciente
            if n > 0:
                p = n / t; H -= p * math.log(p)
        return H / self.log_k


class ConstructorRasgos1s:
    """Uso en vivo:  B = ConstructorRasgos1s(t0_ms); B.libro(t, bp, bq, ap, aq) por cada bookTicker; B.trade(t, q_con_signo) por cada aggTrade;
    fila = B.cerrar(t0 + g·1000) para g = 0, 1, 2 … en orden, cuando ya llegaron los eventos de tiempo < T (marca de agua + gracia).
    `ns` (solo réplica de un día del panel): ignora las actualizaciones de tiempo ≥ t0 + ns·1000 y exige g + h < ns en válido_h."""

    def __init__(self, t0_ms: int, ns: int | None = None):
        if int(t0_ms) % 1000: raise ValueError('t0 debe ser un segundo entero (ms múltiplo de 1000)')
        self.t0 = int(t0_ms); self.ns = ns; self.g = 0
        self._est: dict = {}; self._suma: dict = {}; self._cuenta: dict = {}; self.estado = None
        self._csq: deque = deque([0.0], maxlen=6); self._csn: deque = deque([0.0], maxlen=6)
        self._pend: list = []; self._seq = 0; self._cs = 0.0; self._ca = 0.0
        self._hcs: deque = deque([0.0], maxlen=N_TFI + 1); self._hca: deque = deque([0.0], maxlen=N_TFI + 1)
        self._lm: deque = deque(maxlen=31); self._var = VarMovilPandas(VENT); self._pe = PEMovil(PE_D, PE_W)
        self._bueno: deque = deque(maxlen=VENT); self._malos = 0; self._hist: deque = deque(maxlen=max(HS) + 1)
        self.n_libro = 0; self.n_invalidas = 0; self.n_fuera = 0; self.n_trades = 0; self.tardios_libro = 0; self.tardios_trades = 0; self.t_cerrado = None

    # ------------------------------------------------------------------ eventos
    def libro(self, t: int, bp: float, bq: float, ap: float, aq: float) -> None:
        """Una actualización del mejor nivel (bookTicker) con su tiempo de transacción t (ms)."""
        self.n_libro += 1
        if t < self.t0 or (self.ns is not None and t >= self.t0 + self.ns * 1000): self.n_fuera += 1; return
        if not (ap > bp and bq > 0 and aq > 0): self.n_invalidas += 1; return
        if self.t_cerrado is not None and t < self.t_cerrado:                                           # su segundo ya se plegó: TARDÍO
            self.tardios_libro += 1
            if self.estado is None or t >= self.estado[0]: self.estado = (t, bp, bq, ap, aq)
            return
        s = (t - self.t0) // 1000; e = self._est.get(s)
        if e is None or t >= e[0]: self._est[s] = (t, bp, bq, ap, aq)
        self._suma[s] = self._suma.get(s, 0.0) + aq; self._cuenta[s] = self._cuenta.get(s, 0) + 1

    def libro_lote(self, t, bp, bq, ap, aq) -> None:
        """Un TROZO de actualizaciones (arrays, en orden de fichero): mismo resultado que malla con ese mismo trozo (sumas por segundo con
        np.bincount del trozo y la última por segundo como ultimo_por_segundo). Útil para reproducir el panel bit a bit."""
        t = np.asarray(t, np.int64); bp, bq, ap, aq = (np.asarray(v, np.float64) for v in (bp, bq, ap, aq)); self.n_libro += len(t)
        dentro = t >= self.t0
        if self.ns is not None: dentro &= t < self.t0 + self.ns * 1000
        ok = (ap > bp) & (bq > 0) & (aq > 0) & dentro
        self.n_fuera += int((~dentro).sum()); self.n_invalidas += int((dentro & ~ok).sum()); t, bp, bq, ap, aq = t[ok], bp[ok], bq[ok], ap[ok], aq[ok]
        if not len(t): return
        s = (t - self.t0) // 1000; tarde = t < self.t_cerrado if self.t_cerrado is not None else np.zeros(len(t), bool)
        if tarde.any():                                                                                  # tardíos: uno a uno, como en vivo
            for i in np.flatnonzero(tarde):
                self.n_libro -= 1; self.libro(int(t[i]), float(bp[i]), float(bq[i]), float(ap[i]), float(aq[i]))
            m = ~tarde; t, bp, bq, ap, aq, s = t[m], bp[m], bq[m], ap[m], aq[m], s[m]
            if not len(t): return
        us, inv = np.unique(s, return_inverse=True)
        parcial = np.bincount(inv, weights=aq, minlength=len(us)); cuenta = np.bincount(inv, minlength=len(us))
        o = np.lexsort((np.arange(len(t)), t, s)); ss = s[o]; u = o[np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])]
        for k, sec in enumerate(us.tolist()):
            self._suma[sec] = self._suma.get(sec, 0.0) + float(parcial[k]); self._cuenta[sec] = self._cuenta.get(sec, 0) + int(cuenta[k])
        for i in u.tolist():
            sec = int(s[i]); ti = int(t[i]); e = self._est.get(sec)
            if e is None or ti >= e[0]: self._est[sec] = (ti, float(bp[i]), float(bq[i]), float(ap[i]), float(aq[i]))

    def trade(self, t: int, q_signo: float) -> None:
        """Un aggTrade: tiempo (ms) y cantidad con signo (+ si el agresor compra, − si is_buyer_maker)."""
        self._seq += 1; self.n_trades += 1
        if self.t_cerrado is not None and t < self.t_cerrado: self.tardios_trades += 1
        x = (int(t), self._seq, float(q_signo))
        if not self._pend or x >= self._pend[-1]: self._pend.append(x)
        else: insort(self._pend, x)                                                                      # orden estable por (tiempo, llegada)

    # ------------------------------------------------------------------ cierre de un segundo
    def cerrar(self, T: int) -> dict:
        g = self.g
        if int(T) != self.t0 + g * 1000: raise ValueError(f'cerrar fuera de orden: T={T}, se esperaba {self.t0 + g * 1000}')
        if g >= 1:                                                                                       # pliega el segundo g − 1
            s = g - 1; e = self._est.pop(s, None)
            if e is not None and (self.estado is None or e[0] >= self.estado[0]): self.estado = e
            self._csq.append(self._csq[-1] + self._suma.pop(s, 0.0)); self._csn.append(self._csn[-1] + float(self._cuenta.pop(s, 0)))
        self.g = g + 1; self.t_cerrado = int(T)
        # trades de tiempo < T, en orden (tiempo, llegada) → sumas acumuladas como np.cumsum
        k = bisect_left(self._pend, (int(T),))
        if k:
            for _, _, q in self._pend[:k]:
                self._cs = self._cs + q; self._ca = self._ca + abs(q); self._hcs.append(self._cs); self._hca.append(self._ca)
            del self._pend[:k]
        tfi = (self._cs - self._hcs[0]) / max(self._ca - self._hca[0], 1e-9)
        # estado del mejor nivel
        if self.estado is None:
            mid = bid = ask = obi = dmic = spr = ask_rel = lm = NAN; edad = None
        else:
            tu, bp, bq, ap, aq = self.estado; edad = int(T) - tu; bid, ask = bp, ap
            mid = (bp + ap) / 2; lm = math.log(mid); q = bq + aq
            obi = (bq - aq) / q; mic = bp * aq / q + ap * bq / q; dmic = (mic - mid) / TICK; spr = (ap - bp) / TICK
            n5 = self._csn[-1] - self._csn[0]
            if n5 > 0:
                v = aq / ((self._csq[-1] - self._csq[0]) / n5); ask_rel = math.log(v if v >= 1e-6 else 1e-6)
            else:
                ask_rel = NAN
        lmh = self._lm; r1 = lm - lmh[-1] if len(lmh) >= 1 else NAN
        r5 = lm - lmh[-5] if len(lmh) >= 5 else NAN; r30 = lm - lmh[-30] if len(lmh) >= 30 else NAN
        lmh.append(lm)
        vol60 = self._var.empujar(r1); pe60 = self._pe.empujar(float(np.float32(r1)))
        X = (r1, r5, r30, vol60, obi, dmic, tfi, ask_rel, spr)
        bueno = all(x == x for x in X) and edad is not None and edad <= EDAD_MAX_MS
        if len(self._bueno) == VENT and not self._bueno[0]: self._malos -= 1
        self._bueno.append(bueno); self._malos += (not bueno)
        ven = g >= VENT - 1 and self._malos == 0
        obj = mid == mid and edad is not None and edad <= EDAD_MAX_MS
        objetivos = []
        for h in HS:
            if g - h >= 0 and len(self._hist) >= h:
                gh, mid_h, ven_h = self._hist[-h]
                x = (mid - mid_h) / (TICK / 2); d = float(round(x)) if x == x else NAN
                valido = bool(gh >= G_MIN and (self.ns is None or g < self.ns) and ven_h and obj)
                objetivos.append({'h': h, 'g': gh, 't_ms': self.t0 + gh * 1000, 'd': d, 'valido': valido})
        self._hist.append((g, mid, ven))
        return {'g': g, 't_ms': int(T), 'mid': mid, 'bid': bid, 'ask': ask, 'edad': edad, **dict(zip(NOMBRES, X)), 'pe60': pe60,
                'bueno': bueno, 'ventana_ok': ven, 'objetivos': objetivos}

    def pendientes(self) -> list:
        """Filas (g, t_ms) cuyos objetivos d1/d5 aún no se conocen (para marcarlas no válidas si se corta la serie)."""
        return [(gh, self.t0 + gh * 1000) for gh, _, _ in self._hist]

    def contadores(self) -> dict:
        return {'libro': self.n_libro, 'invalidas': self.n_invalidas, 'antes_de_t0': self.n_fuera, 'trades': self.n_trades, 'tardios_libro': self.tardios_libro,
                'tardios_trades': self.tardios_trades, 'cerrados': self.g, 'trades_pendientes': len(self._pend), 'segundos_abiertos': len(self._est)}


def vector_X(fila: dict) -> np.ndarray:
    return np.array([fila[k] for k in NOMBRES], np.float64)
