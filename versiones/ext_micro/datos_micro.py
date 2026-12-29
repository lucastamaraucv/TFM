"""Datos comunes de la campana micro: panel de 1 s de la tesis (mismo cargador) + rejilla de 100 ms. La prueba congelada no se abre."""
import sys, os
sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/ext_r77_pg1', 'C:/tscmp/ext_r53_r54', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np
MIC, FIN_INT, DES0, DES1 = 'C:/datos_tslif/micro100', '2023-11-19', '2023-11-21', '2023-12-10'
C = {c: i for i, c in enumerate(('medio', 'bq', 'aq', 'spr', 'ofi', 'nact', 'nsube', 'nbaja', 'obi_med', 'vcompra', 'vventa', 'ncompra', 'nventa', 'edad_mov'))}


def panel():
    """X [n, 10] sin escalar, S (t, dcod, nombres, ok, lab, Y, d1), nombres de dia y filas elegibles."""
    import entrenar_r77 as E
    X, S, nom, cand, dd, tr, va = E.cargar(); return X, S, nom, cand, dd, tr, va


def g_de(S, filas): return ((S['t'][filas] % 86_400_000) // 1000).astype(np.int64)


def resumenes(A, g, ventanas=(1, 3, 10, 30), retraso=0):
    """A = rejilla del dia; g = segundo; devuelve [n, F] y nombres. Todo con filas k <= 10 g - retraso (estado y sucesos de tiempo < T - 100*retraso ms)."""
    k = 10*g - retraso; med = A[:, 0].astype(np.float64); bq, aq = A[:, 1].astype(np.float64), A[:, 2].astype(np.float64); obi, sg = (bq - aq)/(bq + aq), lambda x: np.sign(x)*np.log1p(np.abs(x))
    dm = np.r_[0., np.nan_to_num(np.diff(med))]; cum = lambda v: np.r_[0., np.cumsum(np.nan_to_num(v))]
    F = {'u_obi': obi[k], 'u_lbq': np.log1p(bq[k]), 'u_laq': np.log1p(aq[k]), 'u_spr': A[k, 3], 'u_edad': np.log1p(np.minimum(A[k, 13], 6e4))}
    sumas = {'dm': dm, 'adm': np.abs(dm), 'ofi': A[:, 4], 'nact': A[:, 5], 'sv': A[:, 9].astype(np.float64) - A[:, 10], 'vt': A[:, 9].astype(np.float64) + A[:, 10], 'nb': A[:, 11], 'ns': A[:, 12], 'sube': A[:, 6], 'baja': A[:, 7]}
    cs = {c: cum(v) for c, v in sumas.items()}; est = {'obi': obi, 'lbq': np.log1p(bq), 'laq': np.log1p(aq), 'spr': A[:, 3], 'obim': A[:, 8]}; c1 = {c: cum(v) for c, v in est.items()}; c2 = {c: cum(np.square(np.nan_to_num(v))) for c, v in est.items()}
    for w in ventanas:
        s = {c: v[k + 1] - v[k + 1 - w] for c, v in cs.items()}
        for c in ('dm',): F[f'{c}_{w}'] = s[c]
        for c in ('ofi', 'sv'): F[f'{c}_{w}'] = sg(s[c])
        for c in ('adm', 'nact', 'vt', 'nb', 'ns', 'sube', 'baja'): F[f'{c}_{w}'] = np.log1p(s[c])
        F[f'svr_{w}'] = s['sv']/(s['vt'] + 1e-9); F[f'ofip_{w}'] = s['ofi']/(np.exp(c1['lbq'][k + 1]/1 - c1['lbq'][k]) + np.exp(c1['laq'][k + 1] - c1['laq'][k])); F[f'dobi_{w}'] = obi[k] - obi[k - w]
        for c in est:
            m = (c1[c][k + 1] - c1[c][k + 1 - w])/w; F[f'{c}_m{w}'] = m
            if w > 1: F[f'{c}_s{w}'] = np.sqrt(np.maximum((c2[c][k + 1] - c2[c][k + 1 - w])/w - m*m, 0))
    return np.column_stack(list(F.values())).astype(np.float32), list(F)


def matriz(S, nom, dd, filas, **kw):
    """Resumenes para filas del panel (ordenadas), leyendo la rejilla dia a dia."""
    out, nn = None, None
    for d in np.unique(dd[filas]):
        i = np.flatnonzero(dd[filas] == d); A = np.load(f'{MIC}/{nom[d]}.npy'); R, nn = resumenes(A, g_de(S, filas[i]), **kw)
        if out is None: out = np.empty((len(filas), R.shape[1]), np.float32)
        out[i] = R
        m = A[10*g_de(S, filas[i]) + 10, 0] - A[10*g_de(S, filas[i]), 0]; assert np.array_equal(np.sign(m) > 0, S['Y'][filas[i]] > 0) and np.abs(m - S['d1'][filas[i]]).max() < .5, ('etiqueta distinta de la del panel', nom[d])   # la etiqueta original se reproduce
    return out, nn
