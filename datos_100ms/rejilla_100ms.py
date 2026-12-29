"""Tramos de 100 ms EN VIVO, con la misma definición que C:/tscmp/ext_micro/construir_micro.py (los datos con los que se entrenó RG).
El segundo que termina en T se parte en 10 tramos con bordes T − 900, …, T. Estado = última actualización válida de tiempo < borde; sumas = sucesos de
[borde − 100, borde). Precios en ticks de 0,1; `medio` en medios ticks. OFI = Cont, Kukanov y Stoikov (2014), en BTC, sumado por actualización."""
from __future__ import annotations

import zlib
import numpy as np

TICK = 0.1; NT = 10; PASO = 100
CANALES = ('medio', 'bq', 'aq', 'spr', 'ofi', 'nact', 'nsube', 'nbaja', 'obi_med', 'vcompra', 'vventa', 'ncompra', 'nventa', 'edad_mov')
NAN = float('nan')


class Rejilla100:
    def __init__(self, t0: int):
        self.t0 = t0; self.hay = False; self.pb = self.pa = self.qb = self.qa = 0.0; self.med = NAN; self.tmov = None

    def segundo(self, T: int, libro: list, trades: list) -> np.ndarray:
        """libro: [(t, u, bp, bq, ap, aq)] y trades: [(t, id, q, vende)], ordenados por (t, id) y con t < T. Devuelve [10, 14] float32."""
        out = np.empty((NT, len(CANALES)), np.float32); i = j = 0; n, m = len(libro), len(trades)
        for k in range(NT):
            e = T - PASO*(NT - 1 - k); ofi = so = 0.0; na = ns = nbj = cb = cs = 0; vb = vs = 0.0
            while i < n and libro[i][0] < e:
                t, _, bp, bq, ap, aq = libro[i]; i += 1
                if t < self.t0 or not (ap > bp and bq > 0 and aq > 0): continue
                bp = float(round(bp/TICK)); ap = float(round(ap/TICK)); med = bp + ap
                if self.hay:
                    o = 0.0
                    if bp >= self.pb: o += bq
                    if bp <= self.pb: o -= self.qb
                    if ap <= self.pa: o -= aq
                    if ap >= self.pa: o += self.qa
                    ofi += o
                    if med > self.med: ns += 1; self.tmov = t
                    elif med < self.med: nbj += 1; self.tmov = t
                self.hay = True; self.med = med; self.pb, self.pa, self.qb, self.qa = bp, ap, bq, aq; na += 1; so += (bq - aq)/(bq + aq)
            while j < m and trades[j][0] < e:
                t, _, q, vende = trades[j]; j += 1
                if t < self.t0: continue
                if vende: vs += q; cs += 1
                else: vb += q; cb += 1
            if self.hay: a = (self.med, self.qb, self.qa, self.pa - self.pb); ob = so/na if na else (self.qb - self.qa)/(self.qb + self.qa); ed = float(e - self.tmov) if self.tmov is not None else 60000.0
            else: a = (NAN,)*4; ob = ed = NAN
            out[k] = (*a, ofi, na, ns, nbj, ob, vb, vs, cb, cs, ed)
        return out


def empaquetar(A: np.ndarray) -> bytes: return zlib.compress(A.astype('<f4').tobytes(order='F'), 6)      # por canales: comprime mejor


def desempaquetar(b: bytes) -> np.ndarray: return np.frombuffer(zlib.decompress(b), '<f4').reshape((NT, len(CANALES)), order='F')
