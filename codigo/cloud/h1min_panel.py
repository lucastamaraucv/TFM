"""H-1MIN, panel (plans/PREREG_CLOUD_H1MIN_INDICADORES_MODELOS_TIA.md §2): filas, rasgos, etiqueta y bloques de H-L2H para h = 1 (mismo bucle que
hl2h_bookticker.analizar: filas comunes REAL/PLACEBO, 5 bloques de dias contiguos), mas los 62 indicadores de 1 min de la vela que ABRE en el minuto
de la fila (se conocen a su cierre = instante de decision) y sus PLACEBOS (los del mismo minuto del dia siguiente de la lista, como el placebo de H-L2H).
- D (desarrollo) = los dias de H-L2H; regresion obligatoria: con F0 reproduce las AUC registradas de BASE/LIBRO/PLACEBO (|dif| < 1e-9).
- C (confirmacion) = los dias impares; SOLO se construye al abrirlo (uso unico), sin calcular aqui ninguna AUC.
Uso: python h1min_panel.py D | C"""
import json, os, sys, hashlib
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import recursos                                                                           # antes que numpy
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import numpy as np, pandas as pd
import hl2h_bookticker as H

DIR = RAIZ + '/logs_cloud/h1min'; H_MIN = 1


def dias(conjunto):
    d = os.path.join(H.DIR, 'BTCUSDT') if conjunto == 'D' else os.path.join(DIR, 'BTCUSDT_impares')
    fs = sorted(os.path.join(d, x) for x in os.listdir(d) if x.endswith('.npz')); return [dict(np.load(f)) for f in fs]


def construir(conjunto):
    R = dias(conjunto); nd = len(R); bloque = np.arange(nd) * H.NBLOQ // nd
    zi = np.load(os.path.join(DIR, 'ind62_1m.npz')); ti, I = zi['t'], zi['X']; cols = [str(c) for c in zi['columnas']]
    t0 = [int(pd.Timestamp(str(R[j]['dia']), tz='UTC').value // 10 ** 6) for j in range(nd)]
    out = {k: [] for k in ('X', 'Xp', 'I', 'Ip', 'y', 'dia', 'minuto', 't')}
    for j in range(nd):
        Xr, y, nb = H.rasgos_dia(R[j], H_MIN, filtrar=False); Xp, _, _ = H.rasgos_dia(R[j], H_MIN, R[(j + 1) % nd], filtrar=False)
        ok = np.isfinite(Xr).all(1) & np.isfinite(Xp).all(1) & np.isfinite(y) & (y != 0); mi = np.arange(60, 1440 - H_MIN)[ok]
        tm = t0[j] + mi * 60000; k = np.searchsorted(ti, tm); assert (ti[k] == tm).all(), f'faltan velas de 1 min el {R[j]["dia"]}'
        tp = t0[(j + 1) % nd] + mi * 60000; kp = np.searchsorted(ti, tp); assert (ti[kp] == tp).all()
        out['X'].append(Xr[ok]); out['Xp'].append(Xp[ok]); out['I'].append(I[k]); out['Ip'].append(I[kp]); out['y'].append((y[ok] > 0).astype(np.int8))
        out['dia'].append(np.full(ok.sum(), j, np.int16)); out['minuto'].append(mi.astype(np.int16)); out['t'].append(tm)
    P = {k: np.concatenate(v) for k, v in out.items()}; P['bloque'] = bloque[P['dia']].astype(np.int8)
    P['X'], P['Xp'], P['I'], P['Ip'] = (P[k].astype(np.float32) for k in ('X', 'Xp', 'I', 'Ip'))
    meta = {'conjunto': conjunto, 'n_dias': nd, 'dias': [str(x['dia']) for x in R], 'n': int(len(P['y'])), 'n_base': nb, 'columnas_ind': cols,
            'filas_por_bloque': [int((P['bloque'] == b).sum()) for b in range(H.NBLOQ)]}
    if conjunto == 'D':
        reg = json.load(open(os.path.join(H.DIR, 'HL2H_BTCUSDT.json'), encoding='utf-8'))['horizontes']['1']
        meta['regresion'] = regresion(P, nb, reg); assert meta['regresion']['reproduce'], meta['regresion']
    f = os.path.join(DIR, f'panel_{conjunto}.npz'); np.savez(f, **P); meta['sha256_npz'] = hashlib.sha256(open(f, 'rb').read()).hexdigest()
    json.dump(meta, open(os.path.join(DIR, f'panel_{conjunto}.json'), 'w'), indent=1); print(conjunto, meta['n'], 'filas', meta['filas_por_bloque'], flush=True)


def regresion(P, nb, reg):
    """Con F0 (X) y su placebo (Xp), el bucle de H-L2H sobre ESTAS filas debe dar las AUC registradas (filas en orden de dia: mismo resultado)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import rankdata
    auc = lambda y, p: float((rankdata(p)[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (len(y) - y.sum())))
    Pr = {k: [] for k in ('BASE', 'LIBRO', 'PLACEBO')}; Y = []
    for b in range(1, H.NBLOQ):
        tr, te = P['bloque'] < b, P['bloque'] == b
        for nom, M, cols in (('BASE', P['X'], slice(0, nb)), ('LIBRO', P['X'], slice(None)), ('PLACEBO', P['Xp'], slice(None))):
            Xtr = M[tr][:, cols].astype(np.float64); sc = StandardScaler().fit(Xtr); m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr), P['y'][tr])
            Pr[nom].append(m.predict_proba(sc.transform(M[te][:, cols].astype(np.float64)))[:, 1])
        Y.append(P['y'][te])
    yy = np.concatenate(Y); A = {k: auc(yy, np.concatenate(v)) for k, v in Pr.items()}; dif = {k: abs(A[k] - reg['AUC'][k]) for k in A}
    return {'AUC': A, 'dif': dif, 'n_prueba': int(len(yy)), 'reproduce': all(v < 1e-6 for v in dif.values()) and len(yy) == reg['n_filas_prueba']}


if __name__ == '__main__':
    recursos.limitar(); construir(sys.argv[1])
