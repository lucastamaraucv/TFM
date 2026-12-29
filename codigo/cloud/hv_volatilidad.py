"""CLOUD H-V: E20-A0C como pronosticador de volatilidad de BTC a 2 h (pre-registro plans/PREREG_CLOUD_HV_VOLATILIDAD.md).
Etapas:
  rv        <btc_2h_dev.csv> <salida_rv.csv>                       RV por barra de 2 h desde btc_cloud (velas de 5 min)
  evaluar   <btc_2h_dev.csv> <ind62.csv> <rv.csv> <params.npz> <salida.json> [proyecciones=0,1,2,3]
"""
import json, os, sys, time, warnings
AQUI = os.path.dirname(os.path.abspath(__file__))
for _p in (AQUI, os.path.join(AQUI, '..', 'temp_scripts', 'funsearch'), os.path.join(AQUI, '..', 'temp_scripts'), os.path.join(AQUI, '..')):
    if _p not in sys.path: sys.path.insert(0, _p)
import recursos
import numpy as np, pandas as pd
from scipy.linalg import cho_factor, cho_solve
warnings.filterwarnings('ignore')

T0, NB, LB = 16418, 7, 3000
H2 = 7_200_000
LAMS = np.logspace(-1, 7, 9)
ANUAL = np.sqrt(4380.0); COSTE = 5e-4; L_BLOQUE, N_BOOT, SEMILLA = 60, 2000, 20261012


# ---------------------------------------------------------------- datos
def etapa_rv(serie, salida):
    from btc_cloud_datos import conectar, BD
    recursos.limitar(); t = pd.read_csv(serie).t.values.astype(np.int64)
    cn = conectar()
    d = pd.read_sql(f"SELECT open_time_ms, close FROM {BD}.ohlcv WHERE simbolo='BTCUSDT' AND intervalo='5m' AND open_time_ms >= {int(t[0]) - 2 * H2} "
                    f"AND open_time_ms < {int(t[-1]) + H2} ORDER BY open_time_ms", cn); cn.close()
    lc = np.log(d.close.astype(float).values); ret = np.r_[np.nan, np.diff(lc)]; barra = d.open_time_ms.values.astype(np.int64) // H2 * H2
    g = pd.DataFrame({'barra': barra, 'r2': ret ** 2}).groupby('barra').agg(rv=('r2', 'sum'), n5=('r2', 'count'))
    out = pd.DataFrame({'t': t}).merge(g, left_on='t', right_index=True, how='left'); out['n5'] = out.n5.fillna(0).astype(int)
    out.to_csv(salida, index=False)
    print('barras', len(out), '| validas (n5>=20)', int((out.n5 >= 20).sum()), '| rv mediana %.3e' % out.rv.median(), flush=True)


def har4(rv):
    lr = pd.Series(np.maximum(rv, 1e-12)); f = lambda w: np.log(lr.rolling(w, min_periods=1).mean().values)
    return np.column_stack([f(1), f(12), f(84), f(360)])


def hora(t_sig):
    h = (t_sig // H2) % 12; return np.column_stack([(h == k).astype(np.float64) for k in range(1, 12)])


def zscore(M, filas):
    mu = np.nanmean(M[filas], 0); sd = np.nanstd(M[filas], 0) + 1e-12; return np.nan_to_num((M - mu) / sd)


# ---------------------------------------------------------------- ridge con Gram acumulada (un solo pase)
def ridge_walk_forward(F, y, valido, bloques):
    """F (n x d) float32, y (n,) con NaN en no validos. Para cada bloque: lambda por holdout (20 % final del entrenamiento, regla H2),
    reajuste con todo el entrenamiento, prediccion del bloque y varianza residual de entrenamiento. Devuelve pred (n,), info."""
    n, d = F.shape; tareas = []
    for j, B in enumerate(bloques):
        tareas.append((B['cA'] - 1, 'sel', j)); tareas.append((B['s'] - 1, 'fin', j))
    tareas.sort(); G = np.zeros((d, d)); b = np.zeros(d); sf = np.zeros(d); sy = syy = 0.0; cnt = 0; pos = 0
    pred = np.full(n, np.nan); info = {}; lam_sel = {}; CH = 2048
    def solve(G, b, sf, sy, cnt, lam):
        mu = sf / cnt; yb = sy / cnt; Gc = G - cnt * np.outer(mu, mu); bc = b - cnt * mu * yb
        w = cho_solve(cho_factor(Gc + lam * np.eye(d), lower=False, check_finite=False), bc, check_finite=False)
        return w, yb - mu @ w, Gc, bc
    for corte, tipo, j in tareas:
        while pos < corte:                                          # acumula filas validas [pos, corte)
            e = min(corte, pos + CH); m = valido[pos:e]
            if m.any():
                X = F[pos:e][m].astype(np.float64); yy = y[pos:e][m]
                G += X.T @ X; b += X.T @ yy; sf += X.sum(0); sy += yy.sum(); syy += (yy ** 2).sum(); cnt += int(m.sum())
            pos = e
        B = bloques[j]
        if tipo == 'sel':
            hb = valido & (np.arange(n) >= B['cA'] + 1) & (np.arange(n) < B['s'] - 1); mse = []
            for lam in LAMS:
                w, c0, _, _ = solve(G, b, sf, sy, cnt, lam); mse.append(float(np.mean((F[hb].astype(np.float64) @ w + c0 - y[hb]) ** 2)))
            lam_sel[j] = float(LAMS[int(np.argmin(mse))]); info[j] = {'mse_holdout': mse, 'lam': lam_sel[j]}
        else:
            w, c0, Gc, bc = solve(G, b, sf, sy, cnt, lam_sel[j]); ev = np.arange(B['s'], B['s'] + LB)
            pred[ev] = F[ev].astype(np.float64) @ w + c0
            yc2 = syy - cnt * (sy / cnt) ** 2; sse = yc2 - 2 * w @ bc + w @ Gc @ w; info[j]['s2'] = float(sse / cnt); info[j]['n_tr'] = cnt
        recursos.vigilar('ridge')
    return pred, info


# ---------------------------------------------------------------- metricas
def qlike(rv, F):
    q = rv / F; return q - np.log(q) - 1


def ib(n, rng):
    nb = int(np.ceil(n / L_BLOQUE)); st = rng.integers(0, n, nb); return (st[:, None] + np.arange(L_BLOQUE)[None, :]).ravel()[:n] % n


def sharpe(g):
    return float(g.mean() / g.std() * ANUAL)


def etapa_evaluar(serie, ind, rvf, prm_f, salida, proys='0,1,2,3'):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from e20e22_canales import canales
    from e20_hf_sim import simular
    from sklearn.preprocessing import StandardScaler
    from indicadores62 import U_p, escalar
    recursos.limitar(); t0 = time.time(); proys = [int(p) for p in str(proys).split(',')]
    s = pd.read_csv(serie); r = np.nan_to_num(s.r.values.astype(np.float64)); t = s.t.values.astype(np.int64); n = len(r)
    I62 = pd.read_csv(ind).values.astype(np.float64); RV = pd.read_csv(rvf); assert (RV.t.values == t).all()
    rv = RV.rv.values.astype(np.float64); okb = (RV.n5.values >= 20) & (rv > 0)
    rv_f = np.where(okb, rv, np.nan); rv_f = pd.Series(rv_f).ffill().bfill().values          # para HAR4: barras no validas -> ultimo valor
    i = np.arange(n); y = np.full(n, np.nan); y[:-1] = np.log(np.maximum(rv[1:], 1e-12)); val = np.zeros(n, bool); val[:-1] = okb[1:]
    rvn = np.full(n, np.nan); rvn[:-1] = rv[1:]; Rn = np.full(n, np.nan); Rn[:-1] = np.expm1(r[1:])
    tsig = np.r_[t[1:], t[-1] + H2]
    Hh = har4(rv_f); HO = hora(tsig); fit0 = i < T0
    bloques = []
    for j in range(NB):
        st = T0 + LB * j; tr = (i < st - 1) & (i >= 360); idx = np.where(tr)[0]; cA = int(idx[int(0.8 * len(idx))])
        bloques.append({'s': st, 'cA': cA})
    val &= i >= 360; ev = np.zeros(n, bool); ev[T0:T0 + NB * LB] = True
    P = {}                                                           # log-pronosticos
    # EWMA
    s2 = np.empty(n); acc = r[0] ** 2
    for k in range(n): acc = 0.94 * acc + 0.06 * r[k] ** 2; s2[k] = acc
    P['EWMA'] = np.full(n, np.nan); S2 = {}
    for j, B in enumerate(bloques):
        tr = val & (i < B['s'] - 1); kf = np.mean(rvn[tr]) / np.mean(s2[tr]); e_ = np.arange(B['s'], B['s'] + LB); P['EWMA'][e_] = np.log(kf * s2[e_]); S2[('EWMA', j)] = 0.0
    # HAR-S (MCO)
    X = np.column_stack([np.ones(n), Hh, HO]); P['HAR-S'] = np.full(n, np.nan)
    for j, B in enumerate(bloques):
        tr = val & (i < B['s'] - 1); w = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; e_ = np.arange(B['s'], B['s'] + LB)
        P['HAR-S'][e_] = X[e_] @ w; S2[('HAR-S', j)] = float(np.mean((X[tr] @ w - y[tr]) ** 2))
    # RIDGE y GBM con la MISMA informacion
    T = np.arange(1, n - 1); Z = np.zeros((n, 77)); Z[T] = np.hstack([U_p(r, T, T0), canales(r, [5, 22, 60])[T], escalar(I62, i < T0)[T]])
    FR = np.hstack([zscore(Z, fit0), zscore(Hh, fit0), HO]).astype(np.float32)
    P['RIDGE'], inf = ridge_walk_forward(FR, y, val, bloques)
    for j in range(NB): S2[('RIDGE', j)] = inf[j]['s2']
    P['GBM'] = np.full(n, np.nan)
    for j, B in enumerate(bloques):
        tr = val & (i < B['s'] - 1); e_ = np.arange(B['s'], B['s'] + LB); ps = []; rs = []
        for sd in (701, 703, 704, 705):
            mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=sd).fit(FR[tr], y[tr])
            ps.append(mdl.predict(FR[e_])); rs.append(mdl.predict(FR[tr]))
        P['GBM'][e_] = np.mean(ps, 0); S2[('GBM', j)] = float(np.mean((np.mean(rs, 0) - y[tr]) ** 2))
        print('GBM bloque', j, '%.0fs' % (time.time() - t0), flush=True)
    print('rivales listos %.0fs RAM %.0f MB' % (time.time() - t0, recursos.ram_mb()), flush=True)
    # E20-V
    prm = dict(np.load(prm_f)); ch = np.hstack([escalar(I62, i < T0), canales(r, [5, 22, 60]), np.tanh(zscore(Hh, fit0) / 2.0)])
    pe, s2e = [], {j: [] for j in range(NB)}
    for p in proys:
        Xs, _ = simular(r, prm, float(np.std(r[1:T0])), canales=ch, in_seed=p)
        mu = Xs[fit0].mean(0, dtype=np.float64); sd = Xs[fit0].std(0, dtype=np.float64)       # = StandardScaler (ddof 0), en float32 in situ
        Xs -= mu.astype(np.float32); Xs /= np.where(sd > 0, sd, 1.0).astype(np.float32)
        np.nan_to_num(Xs, copy=False); np.clip(Xs, -10, 10, out=Xs)
        FE = np.hstack([Xs, zscore(Hh, fit0).astype(np.float32), HO.astype(np.float32)]); del Xs
        pp, inf = ridge_walk_forward(FE, y, val, bloques); del FE; pe.append(pp)
        for j in range(NB): s2e[j].append(inf[j]['s2'])
        print('E20 proyeccion', p, 'lams', [inf[j]['lam'] for j in range(NB)], '%.0fs RAM %.0f MB' % (time.time() - t0, recursos.ram_mb()), flush=True)
    P['E20-V'] = np.mean(pe, 0)
    for j in range(NB): S2[('E20-V', j)] = float(np.mean(s2e[j]))
    # pronostico de varianza F = exp(y_hat + s2/2) y metricas
    bl = np.full(n, -1)
    for j, B in enumerate(bloques): bl[B['s']:B['s'] + LB] = j
    m_ev = ev & val; Fv = {}
    for k, v in P.items():
        Fk = np.full(n, np.nan)
        for j in range(NB): e_ = bl == j; Fk[e_] = np.exp(v[e_] + S2[(k, j)] / 2)
        Fv[k] = Fk
    res = {'n_eval_validas': int(m_ev.sum()), 'modelos': {}}
    for k, Fk in Fv.items():
        ql = qlike(rvn[m_ev], Fk[m_ev]); mse = (np.log(Fk[m_ev]) - y[m_ev]) ** 2
        res['modelos'][k] = {'QLIKE': float(ql.mean()), 'MSE_log': float(mse.mean()),
                             'QLIKE_por_bloque': [float(qlike(rvn[m_ev & (bl == j)], Fk[m_ev & (bl == j)]).mean()) for j in range(NB)]}
    # vol targeting (todas las filas del bloque; w = 0 al iniciar cada bloque)
    G = {}
    for k, Fk in Fv.items():
        g = []
        for j, B in enumerate(bloques):
            tr = val & (i < B['s'] - 1); so = np.median(np.sqrt(rvn[tr])); e_ = np.arange(B['s'], B['s'] + LB)
            w = np.minimum(2.0, so / np.sqrt(Fk[e_])); dw = np.abs(np.diff(np.r_[0.0, w])); g.append(w * Rn[e_] - COSTE * dw)
        G[k] = np.concatenate(g); res['modelos'][k]['sharpe_vol_target'] = sharpe(G[k]); res['modelos'][k]['rotacion'] = None
    bh = np.concatenate([Rn[np.arange(B['s'], B['s'] + LB)] for B in bloques]); res['comprar_mantener_sharpe'] = sharpe(bh)
    # bootstrap pareado
    rng = np.random.default_rng(SEMILLA); qv = {k: qlike(rvn[m_ev], Fv[k][m_ev]) for k in Fv}; nq = int(m_ev.sum()); ng = len(bh)
    d1, d2, d3 = [], [], []
    for _ in range(N_BOOT):
        ix = ib(nq, rng); mE = qv['E20-V'][ix].mean()
        d1.append(mE - 0.98 * qv['HAR-S'][ix].mean()); d2.append(mE - 0.99 * min(qv['RIDGE'][ix].mean(), qv['GBM'][ix].mean()))
        jx = ib(ng, rng); d3.append(sharpe(G['E20-V'][jx]) - max(sharpe(G['HAR-S'][jx]), sharpe(G['RIDGE'][jx]), sharpe(G['GBM'][jx])))
    M = res['modelos']; pc = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res['hipotesis'] = {
        'V1': {'QLIKE_E20': M['E20-V']['QLIKE'], 'QLIKE_HAR_S': M['HAR-S']['QLIKE'], 'ic95_E20_menos_0.98HAR': pc(d1),
               'pasa': bool(M['E20-V']['QLIKE'] <= 0.98 * M['HAR-S']['QLIKE'] and np.percentile(d1, 97.5) < 0)},
        'V2': {'min_rivales': min(M['RIDGE']['QLIKE'], M['GBM']['QLIKE']), 'ic95_E20_menos_0.99min': pc(d2),
               'pasa': bool(M['E20-V']['QLIKE'] <= 0.99 * min(M['RIDGE']['QLIKE'], M['GBM']['QLIKE']) and np.percentile(d2, 97.5) < 0)},
        'V3': {'dSharpe': M['E20-V']['sharpe_vol_target'] - max(M[k]['sharpe_vol_target'] for k in ('HAR-S', 'RIDGE', 'GBM')), 'ic95': pc(d3),
               'pasa': bool(M['E20-V']['sharpe_vol_target'] - max(M[k]['sharpe_vol_target'] for k in ('HAR-S', 'RIDGE', 'GBM')) >= 0.10 and np.percentile(d3, 2.5) > 0)}}
    res['proyecciones'] = proys; res['segundos'] = round(time.time() - t0); res['ram_mb'] = recursos.ram_mb()
    np.savez_compressed(salida.replace('.json', '_pred.npz'), **{k.replace('-', '_'): v for k, v in P.items()}, y=y, val=val, ev=ev)
    json.dump(res, open(salida, 'w'), indent=1)
    print(json.dumps({k: {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != 'QLIKE_por_bloque'} for k, v in M.items()}, indent=1))
    print(json.dumps(res['hipotesis'], indent=1)); print('comprar y mantener', res['comprar_mantener_sharpe'])


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'rv': etapa_rv(*a[1:3])
    elif a[0] == 'evaluar': etapa_evaluar(*a[1:])
    else: sys.exit(__doc__)
