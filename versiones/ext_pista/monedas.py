"""Monedas escondidas en Bitcoin real (00_protocolo_pista.md). Todo sale de un sorteo fijo por fila: las redes ven exactamente las mismas monedas y las mismas etiquetas.
Una moneda es un bit al azar escrito como +2,75 o -2,75 en un canal de un segundo lejano. Los valores reales de esos cuatro canales no pasan de 2,59. No se toca ninguno de los 11 últimos segundos."""
import numpy as np
CANALES, ALTO, CERCA, LEJOS = (12, 14, 6, 4), 2.75, 11, 31                                 # flujo del libro, volumen con signo, desequilibrio de operaciones y desequilibrio del libro
OBI, SEMILLA = 4, 20261227
COND = {'N3q20': (3, .20, False), 'N2q20': (2, .20, False), 'TRq20': (3, .20, True), 'N3q10': (3, .10, False), 'N1q20': (1, .20, False)}   # nivel, intensidad, trampa


def azar(f, k):
    """Entero de 64 bits por fila y propósito k (splitmix64). Sin estado: da igual el orden o el tamaño del lote."""
    M = np.uint64; z = (np.asarray(f).astype(M)*M(64) + M(k) + M(SEMILLA)*M(1 << 32)) * M(0x9E3779B97F4A7C15)
    z = (z ^ (z >> M(30)))*M(0xBF58476D1CE4E5B9); z = (z ^ (z >> M(27)))*M(0x94D049BB133111EB); return z ^ (z >> M(31))


def sorteo(f, nivel):
    """-> bits [n, m] y retardos [n, m], m = 4 monedas en el nivel 3 y una en los otros. Retardos distintos entre sí."""
    m = 4 if nivel == 3 else 1; n = len(f); bits = np.stack([(azar(f, k) >> np.uint64(40)).astype(np.int64) & 1 for k in range(m)], 1)
    if nivel == 1: return bits, np.full((n, 1), 20)
    libres = LEJOS - CERCA + 1; L = np.zeros((n, m), np.int64)
    for k in range(m):                                                                    # sorteo sin repetir: la k-ésima elige entre los sitios que quedan
        v = (azar(f, 8 + k) >> np.uint64(20)).astype(np.int64) % (libres - k)
        for j in np.sort(L[:, :k], 1).T: v = v + (v >= j)
        L[:, k] = v
    return bits, L + CERCA


def cual(obi, cortes, nivel): return np.searchsorted(cortes, obi, side='right') if nivel == 3 else np.zeros(len(obi), np.int64)


def etiqueta(f, y, obi, cortes, cond):
    """-> etiqueta mezclada, bit que vale, máscara de filas que decide la moneda. En la trampa decide un bit ajeno, que no está escrito en ningún sitio."""
    nivel, q, trampa = COND[cond]; bits, _ = sorteo(f, nivel); b = bits[np.arange(len(f)), cual(obi, cortes, nivel)]; g = (azar(f, 20) >> np.uint64(11)).astype(np.float64)/2**53 < q
    d = (azar(f, 21) >> np.uint64(40)).astype(np.int64) & 1 if trampa else b; return np.where(g, d, y), b, g


def esconder(x, f, nivel):
    """Escribe las monedas en la ventana x [n, 32, canales] (posición 31 = segundo actual). Modifica x."""
    bits, L = sorteo(f, nivel); n = np.arange(len(f))
    for k in range(bits.shape[1]): x[n, 31 - L[:, k], CANALES[k]] = np.where(bits[:, k] == 1, ALTO, -ALTO)
    return x


def poner(Datos, cond, inventadas=False, borrar=False):
    """Datos de entrenar_micro con las monedas puestas. inventadas: etiqueta al azar en todas las filas, para ensayar. borrar: mismas etiquetas, pero sin escribir las monedas."""
    nivel = COND[cond][0]

    class ConMonedas(Datos):
        def __init__(self):
            super().__init__(); f = np.unique(np.concatenate([self.ft, self.fp, self.fm])); obi = lambda g: np.concatenate([np.asarray(self.X[g[i:i + 500_000], OBI]) for i in range(0, len(g), 500_000)])
            self.cortes = np.quantile(obi(self.ft).astype(np.float64), [.25, .5, .75]); self.Yreal = self.Y; y = self.Y[f]; assert np.isin(y, (0, 1)).all(); v, _, _ = etiqueta(f, y, obi(f), self.cortes, cond)
            if inventadas: v = (azar(f, 30) >> np.uint64(40)).astype(np.int64) & 1
            self.Y = self.Y.copy(); self.Y[f] = v.astype(self.Y.dtype)
        def x1(self, f): x = super().x1(f); return x if borrar else esconder(x, f, nivel)
    return ConMonedas()
