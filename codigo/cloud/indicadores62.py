"""Fase 0b: los 62 indicadores tecnicos causales de 2 h EN BRUTO (misma funcion `indicadores` de code/temp_scripts/e20btc_indicadores2h.py,
como e20_hf_ind_crudos.py), calculados sobre el OHLCV de 2 h de btc_cloud y alineados fila a fila con la serie.
Verificacion: reproducir el AUC de LOGIT (U + C22 + 62, rivales de n96_libros) de los 7 bloques de N102 (meta.npz / precomputo.json).
Uso: python indicadores62.py <btc_2h_dev.csv> <btc_2h_ohlcv_dev.csv> <salida_ind62.csv> [--verificar <precomputo.json>]
"""
import hashlib, json, os, sys, time, warnings
AQUI = os.path.dirname(os.path.abspath(__file__)); TS = os.path.join(AQUI, '..', 'temp_scripts')
for _p in (AQUI, TS, os.path.join(AQUI, '..')):
    if _p not in sys.path: sys.path.insert(0, _p)
import recursos
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
T0, NB, LB = 16418, 7, 3000


def U_p(x, T, TRc):
    """Reimplementacion de n97_replica.U_p / e20bp.preparar (sin torch): lags 0..4 de tanh(r/2s) y tanh(|r|/2m), s y m con filas < TRc."""
    Y = x[1:]; Tt = np.arange(len(x) - 1); tr = Tt < TRc
    r_t = np.concatenate([[0.0], Y[:-1]]); s = np.std(r_t[tr]); m = np.mean(np.abs(r_t[tr]))
    lag = lambda v, k: v if k == 0 else np.concatenate([np.zeros(k), v[:-k]])
    U = np.column_stack([np.tanh(lag(r_t, k) / (2 * s)) for k in range(5)] + [np.tanh(lag(np.abs(r_t), k) / (2 * m)) for k in range(5)])
    return U.astype(np.float32)[T]


def escalar(M, tr):
    mu = np.nanmean(M[tr], 0); sd = np.nanstd(M[tr], 0) + 1e-12
    return np.tanh(np.clip(np.nan_to_num((M - mu) / sd, nan=0.0), -8, 8) / 2.0)


def _pandas_ta_0314():
    """El proyecto uso pandas_ta 0.3.14b (ya no esta en PyPI). pandas_ta 0.4.x cambia definiciones y el orden de columnas
    (p. ej. adx = [ADX, ADXR, DMP, DMN]; el codigo original indexa por posicion). Se usa el fork pandas-ta-classic 0.3.14b1
    como modulo `pandas_ta` (alias numpy.NaN, retirado en numpy 2), sin tocar code/temp_scripts."""
    import numpy
    if not hasattr(numpy, 'NaN'): numpy.NaN = numpy.nan
    import pandas_ta_classic
    sys.modules['pandas_ta'] = pandas_ta_classic
    return pandas_ta_classic.version


def calcular(serie, ohlcv_csv, salida):
    print('pandas_ta usado:', _pandas_ta_0314(), flush=True)
    from e20btc_indicadores2h import indicadores
    ser = pd.read_csv(serie); o = pd.read_csv(ohlcv_csv).set_index('t')
    IND, G = indicadores(o)
    f = pd.DataFrame({'t': ser.t.values}).merge(IND.reset_index(), on='t', how='left'); assert len(f) == len(ser)
    X = f[IND.columns].astype(np.float64).replace([np.inf, -np.inf], np.nan)
    X.columns = [f'ind{i}' for i in range(X.shape[1])]; X.to_csv(salida, index=False)
    h = hashlib.sha256(open(salida, 'rb').read()).hexdigest()
    print('filas', len(X), '| indicadores', X.shape[1], '| NaN por fila (media) %.3f' % float(X.isna().sum(1).mean()), '| sha256', h[:16], flush=True)
    return X.values, list(IND.columns), h


def verificar(serie, I62, precomputo):
    """Regresion: LOGIT de N102 por bloque (U + C22 + 62 escalados con filas < T0; StandardScaler y C = 1 por bloque)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    from e20e22_canales import canales
    r = np.nan_to_num(pd.read_csv(serie).r.values.astype(np.float64)); n = len(r)
    T = np.arange(1, n - 1); y = (r[T + 1] > 0).astype(int)
    Zr = np.hstack([U_p(r, T, T0), canales(r, [5, 22, 60])[T], escalar(I62, np.arange(n) < T0)[T]])
    ref = json.load(open(precomputo, encoding='utf-8'))['bloques']; out = []
    for j in range(NB):
        s = T0 + LB * j; tr = T < s - 1; ev = (T >= s) & (T < s + LB)
        Zx = StandardScaler().fit(Zr[tr]).transform(Zr)
        p = LogisticRegression(C=1.0, max_iter=3000).fit(Zx[tr], y[tr]).predict_proba(Zx[ev])[:, 1]
        a = float(roc_auc_score(y[ev], p)); out.append({'j': j, 'auc_LOGIT': a, 'ref': ref[j]['auc_LOGIT'], 'dif': a - ref[j]['auc_LOGIT']})
        print(out[-1], flush=True)
    mx = max(abs(o['dif']) for o in out); print('max |dif| LOGIT = %.2e  ->  %s' % (mx, 'IDENTICO (<=1e-5)' if mx <= 1e-5 else 'DISTINTO'), flush=True)
    return out, mx


if __name__ == '__main__':
    recursos.limitar(); t0 = time.time(); a = sys.argv[1:]
    I62, cols, h = calcular(a[0], a[1], a[2])
    res = {'sha256_ind62': h, 'columnas': cols}
    if '--verificar' in a:
        out, mx = verificar(a[0], I62, a[a.index('--verificar') + 1]); res.update({'regresion_logit': out, 'max_abs_dif': mx, 'identico': bool(mx <= 1e-5)})
    res['segundos'] = round(time.time() - t0); res['ram_mb'] = recursos.ram_mb()
    json.dump(res, open(a[2].replace('.csv', '_manifiesto.json'), 'w'), indent=1)
