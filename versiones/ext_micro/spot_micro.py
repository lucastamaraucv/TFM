"""Rasgos del mercado al contado (velas de 1 s de BTCUSDT en Binance, ya en el disco) alineados con el panel. En T solo se usa la vela que abre en T - 1 s, es decir, operaciones de tiempo < T. Dias <= 2024-01-13."""
import sys, zipfile, glob; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, pandas as pd, datos_micro as D
RS = 'C:/datos_tslif/raw/klines_1s/BTCUSDT/BTCUSDT-1s-'; T0, T1 = 1_684_108_800_000, 1_705_190_400_000                         # 15/05/2023 00:00 a 14/01/2024 00:00 UTC


def series():
    """Rejilla continua de 1 s: cierre (arrastrado), volumen, volumen comprador, operaciones. Indice i = vela que abre en T0 + 1000 i."""
    n = (T1 - T0)//1000; c = np.full(n, np.nan); v = np.zeros((n, 3)); leidas = 0
    for m in ('2023-05', '2023-06', '2023-07', '2023-08', '2023-09', '2023-10', '2023-11', '2023-12', '2024-01'):
        z = zipfile.ZipFile(RS + m + '.zip'); d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4, 5, 8, 9], nrows=13*86400 if m == '2024-01' else None).apply(pd.to_numeric, errors='coerce').dropna(); t = d[0].to_numpy(np.int64); k = (t >= T0) & (t < T1); i = (t[k] - T0)//1000; c[i] = d[4].to_numpy()[k]; v[i] = d[[5, 9, 8]].to_numpy()[k]; leidas += int(k.sum())
    print('velas leidas', leidas, 'de', n, flush=True); return pd.Series(c).ffill().to_numpy(), v


def rasgos(S, nom, dd, filas, c, v):
    """Devuelve [n, F] y nombres. Base = log(medio del futuro en T) - log(ultimo precio al contado antes de T), centrada con su media de 60, 300 y 1 800 s anteriores."""
    lc = np.log(c); cs = np.vstack([np.zeros(3), np.cumsum(v, 0)]); out = None
    for d in np.unique(dd[filas]):
        q = np.flatnonzero(dd[filas] == d); g = D.g_de(S, filas[q]); i = (S['t'][filas[q]] - T0)//1000 - 1; med = np.log(np.load(f'{D.MIC}/{nom[d]}.npy', mmap_mode='r')[::10, 0].astype(np.float64)*.05); j0 = i[0] - g[0]; n = len(med); gg = np.arange(n); b = med - lc[np.minimum(j0 + gg, len(lc) - 1)]; ok = np.isfinite(b); cb, cn = np.r_[0., np.cumsum(np.where(ok, b, 0))], np.r_[0, np.cumsum(ok)]
        F = {'s_ed': np.log1p(v[i, 2])}
        for w in (60, 300, 1800): a = np.maximum(g + 1 - w, 0); F[f'base_c{w}'] = 1e4*(b[g] - (cb[g + 1] - cb[a])/np.maximum(cn[g + 1] - cn[a], 1))
        for w in (1, 3, 10): F[f'dbase{w}'] = 1e4*(b[g] - b[np.maximum(g - w, 0)])
        for w in (1, 3, 10, 30): s = cs[i + 1] - cs[i + 1 - w]; F[f's_r{w}'] = 1e4*(lc[i] - lc[i - w]); F[f's_flujo{w}'] = np.where(s[:, 0] > 0, (2*s[:, 1] - s[:, 0])/(s[:, 0] + 1e-9), 0); F[f's_vol{w}'] = np.log1p(s[:, 0])
        R = np.nan_to_num(np.column_stack(list(F.values()))).astype(np.float32)
        if out is None: out = np.empty((len(filas), R.shape[1]), np.float32)
        out[q] = R
    return out, list(F)
