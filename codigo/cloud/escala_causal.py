"""ESC: re-escala CAUSAL de la entrada solo en evaluación (diagnóstico exploratorio en C, 2026-10-21; PLAN_B §2n; pendiente de revisión r335 J1/J2).
Motivo: b4 tiene volatilidad fuera del rango del entrenamiento y la entrada estandarizada con las estadísticas FIJAS del entrenamiento sale de
escala (dispersión 1,3–1,7×; |z| > 3 de 1,2 % a 3,4 %). ESC re-escala cada día del bloque evaluado con las filas válidas del panel de los K días
ANTERIORES de la lista (nunca el propio día ni posteriores), en el espacio z del entrenamiento (el mismo para TIA-LIF-MS y para los rivales):
  'escala': z' = z / RMS(z de los K días anteriores)      (no re-centra; el modo del diagnóstico de C con mejor resultado — elegido A POSTERIORI)
  'z':      z' = (z − media) / desviación de esos días
Las filas del panel (P['dia'], P['bloque']) definen los días y las filas válidas, así que TIA-LIF-MS (rejilla de minutos G) y los rivales (matriz
de filas Z) reciben factores IDÉNTICOS. Fuera del bloque evaluado no cambia nada.
Uso: python escala_causal.py prueba"""
import numpy as np

K_DEF, MODO_DEF = 14, 'escala'


def factores(Zf, dia, dias_ev, K=K_DEF, modo=MODO_DEF):
    """{d: (centro, escala)} con las filas de los días [d − K, d) (índice de día de la lista); Zf: filas del panel en espacio z."""
    out = {}
    for d in dias_ev:
        m = (dia >= d - K) & (dia < d); Z = np.asarray(Zf[m], np.float64)                       # r338: factores en float64
        if not m.any(): raise ValueError(f'día {d}: sin filas en los {K} días anteriores')
        out[int(d)] = (Z.mean(0), Z.std(0) + 1e-6) if modo == 'z' else (np.zeros(Z.shape[1]), np.sqrt((Z ** 2).mean(0) + 1e-6))
    return out


def aplicar_filas(Zf, dia, bloque, bb, K=K_DEF, modo=MODO_DEF):
    """Rivales: devuelve una copia de Zf (filas del panel) con los días del bloque bb re-escalados."""
    Z2 = np.array(Zf, copy=True); ev = bloque == bb
    for d, (c, s) in factores(Zf, dia, np.unique(dia[ev]), K, modo).items():
        m = ev & (dia == d); Z2[m] = ((np.asarray(Zf[m], np.float64) - c) / s).astype(Z2.dtype)
    return Z2


def aplicar_rejilla(G, pos, bloque, bb, K=K_DEF, modo=MODO_DEF, cols=None):
    """TIA-LIF-MS: G = rejilla [días × 1440, F] en espacio z (h1min_tia.datos); pos = fila de la rejilla de cada fila del panel.
    Re-escala los 1440 minutos de cada día del bloque bb con los factores de las filas del panel de los K días anteriores."""
    G2 = G.copy(); dia = pos // 1440; cc = np.arange(G.shape[1]) if cols is None else np.asarray(cols)   # cols: solo esas columnas (r338: MAGG intacto)
    for d, (c, s) in factores(G[pos][:, cc], dia, np.unique(dia[bloque == bb]), K, modo).items():
        sl = slice(d * 1440, (d + 1) * 1440); G2[sl, cc] = ((np.asarray(G[sl][:, cc], np.float64) - c) / s).astype(G.dtype)
    return G2


def prueba():
    rng = np.random.default_rng(7); nd, F = 40, 5
    dia = np.repeat(np.arange(nd), 30); bloque = np.minimum(dia // 10, 3); n = len(dia)
    pos = dia * 1440 + np.tile(np.arange(60, 90), nd); G = rng.normal(0, 1, (nd * 1440, F)).astype(np.float64)
    G[30 * 1440:] *= 3.0                                                                         # el bloque 3 con escala triple
    Zf = G[pos]
    for modo in ('escala', 'z'):
        G2 = aplicar_rejilla(G, pos, bloque, 3, 14, modo); Z2 = aplicar_filas(Zf, dia, bloque, 3, 14, modo)
        assert np.allclose(G2[pos], Z2), 'rejilla y filas no coinciden'                         # (1) MS y rivales reciben lo mismo
        assert np.array_equal(G2[:30 * 1440], G[:30 * 1440]) and np.array_equal(Z2[bloque < 3], Zf[bloque < 3]), 'tocó días fuera del bloque'
        Gf = G.copy(); Gf[35 * 1440:] += 100.0                                                  # (2) causalidad: alterar el futuro no cambia los días previos
        G3 = aplicar_rejilla(Gf, pos, bloque, 3, 14, modo)
        assert np.array_equal(G3[30 * 1440:35 * 1440], G2[30 * 1440:35 * 1440]), 'no causal'
        assert not np.array_equal(G3[35 * 1440 + 1440 * 2:36 * 1440 + 1440 * 2], G2[35 * 1440 + 1440 * 2:36 * 1440 + 1440 * 2])
    fa = factores(Zf, dia, [39], 14, 'escala')[39][1]; assert np.all((fa > 2.0) & (fa < 4.0)), fa  # (3) tras 10 días a escala 3, el factor ≈ 2,4
    fb = factores(Zf, dia, [20], 14, 'escala')[20][1]; assert np.all(np.abs(fb - 1) < 0.2), fb      #     y sin cambio de escala ≈ 1
    try: factores(Zf, dia, [0], 14); raise AssertionError('aceptó un día sin historia')
    except ValueError: pass
    print('PRUEBA_ESCALA_CAUSAL_OK: rejilla = filas; solo el bloque evaluado; causal; factores ≈ escala real; sin historia → error', flush=True)


if __name__ == '__main__':
    import sys
    prueba() if sys.argv[1:2] == ['prueba'] else sys.exit(__doc__)
