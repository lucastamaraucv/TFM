"""CLOUD H-L: cribado L1 de posicionamiento (familia M) y libro (familia D) para la direccion de BTC a 2 h (pre-registro plans/PREREG_CLOUD_HL_POSICIONAMIENTO_LIBRO.md).
Uso: python hl_evaluar.py <btc_2h_dev.csv> <ind62_crudos.csv> <salida.json>     (MYSQL_PWD en el entorno)
"""
import json, os, sys, time, warnings
AQUI = os.path.dirname(os.path.abspath(__file__))
for _p in (AQUI, os.path.join(AQUI, '..', 'temp_scripts', 'funsearch'), os.path.join(AQUI, '..', 'temp_scripts'), os.path.join(AQUI, '..')):
    if _p not in sys.path: sys.path.insert(0, _p)
import recursos
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import rsp
from btc_cloud_datos import BD, conectar
from hr_ablacion_rsp import metricas

T0, NB, LB, H2 = 16418, 7, 3000, 7_200_000
M5, SEM, NREP, BLQ = 300_000, 20261010, 1000, 60
NOM_M = ['M1_dOI_2h', 'M2_dOI_24h', 'M3_x_por_dOI', 'M4_ls_top_pos', 'M5_d24_ls_top_pos', 'M6_ls_global', 'M7_d2_ls_global', 'M8_taker_fut']
SIM = 'BTCUSDT'                                                                    # simbolo leido de btc_cloud (hl2_canales lo cambia)
NOM_D = ['D1_imb1', 'D2_imb5', 'D3_imb1_media', 'D4_d_imb1', 'D5_liquidez_rel', 'D6_x_por_imb1']


def leer(tabla, cols):
    cn = conectar(); cur = cn.cursor()
    cur.execute(f"SELECT t_ms, {', '.join(cols)} FROM {BD}.{tabla} WHERE simbolo=%s ORDER BY t_ms", (SIM,)); a = np.array(cur.fetchall(), dtype=np.float64); cn.close()
    return a[:, 0].astype(np.int64), a[:, 1:]


def fila_hasta(tau, lim, viejo):
    """Indice de la ultima fila con tau <= lim, o -1 si no existe o es mas vieja que lim - viejo."""
    j = np.searchsorted(tau, lim, side='right') - 1; ok = (j >= 0)
    ok[ok] &= tau[j[ok]] >= lim[ok] - viejo
    return np.where(ok, j, -1)


def familia_M(C, x, L):
    tau, A = leer('fut_metrics', ['oi', 'ls_top_pos', 'ls_global', 'taker_ls'])
    with np.errstate(divide='ignore', invalid='ignore'):
        loi, ltp, lgl, ltk = np.log(A[:, 0]), np.log(A[:, 1]), np.log(A[:, 2]), np.log(A[:, 3])
    g = lambda v, j: np.where(j >= 0, v[np.maximum(j, 0)], np.nan)
    j0 = fila_hasta(tau, C - L, 30 * 60_000); j2 = fila_hasta(tau, C - H2 - L, 30 * 60_000); j24 = fila_hasta(tau, C - 12 * H2 - L, 30 * 60_000)
    M = np.full((len(C), 8), np.nan)
    M[:, 0] = g(loi, j0) - g(loi, j2); M[:, 1] = g(loi, j0) - g(loi, j24)
    M[:, 3] = g(ltp, j0); M[:, 4] = g(ltp, j0) - g(ltp, j24); M[:, 5] = g(lgl, j0); M[:, 6] = g(lgl, j0) - g(lgl, j2)
    fk = np.isfinite(ltk); cs = np.concatenate([[0.0], np.cumsum(np.where(fk, ltk, 0.0))]); cn = np.concatenate([[0], np.cumsum(fk)])
    a = np.searchsorted(tau, C - H2, side='left'); b = np.searchsorted(tau, C - L, side='right'); k = cn[b] - cn[a]
    M[:, 7] = np.where(k >= 12, (cs[b] - cs[a]) / np.maximum(k, 1), np.nan)            # al menos la mitad de las 23 filas de la barra
    return M, {'filas_metrics': int(len(tau)), 'desde_ms': int(tau[0]), 'hasta_ms': int(tau[-1])}


def familia_D(C, x):
    E, A = leer('fut_libro_5m', ['v_m1', 'v_p1', 'v_m5', 'v_p5'])
    imb1 = (A[:, 0] - A[:, 1]) / (A[:, 0] + A[:, 1]); imb5 = (A[:, 2] - A[:, 3]) / (A[:, 2] + A[:, 3]); liq = np.log(A[:, 0] + A[:, 1])
    g = lambda v, j: np.where(j >= 0, v[np.maximum(j, 0)], np.nan)
    j0 = fila_hasta(E, C, 15 * 60_000)                                                     # cubo E <= C (instantanea ts < C)
    jf = np.searchsorted(E, C - H2 + M5, side='left'); jf = np.where((jf < len(E)) & (E[np.minimum(jf, len(E) - 1)] <= C - H2 + 3 * M5), jf, -1)
    D = np.full((len(C), 6), np.nan)
    D[:, 0] = g(imb1, j0); D[:, 1] = g(imb5, j0); D[:, 3] = D[:, 0] - g(imb1, jf)
    cs = np.concatenate([[0.0], np.cumsum(imb1)]); a = np.searchsorted(E, C - H2, side='right'); b = np.searchsorted(E, C, side='right'); k = b - a
    D[:, 2] = np.where(k >= 12, (cs[b] - cs[a]) / np.maximum(k, 1), np.nan)
    lq = g(liq, j0); med = pd.Series(lq).rolling(360, min_periods=180).median().shift(1).values; D[:, 4] = lq - med
    return D, {'filas_libro': int(len(E)), 'desde_ms': int(E[0]), 'hasta_ms': int(E[-1])}


def auc_rapido(y, p):
    o = np.argsort(p, kind='mergesort'); rk = np.empty(len(p)); rk[o] = np.arange(1, len(p) + 1)
    ps = np.sort(p); _, ini, cnt = np.unique(ps, return_index=True, return_counts=True)           # rangos medios en empates
    if len(cnt) < len(p):
        med = ini + (cnt + 1) / 2.0; rk = med[np.searchsorted(ps[ini], p)]
    n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logit(Z, yd, tr, ev):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Z[tr]); return LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Z[tr]), yd[tr]).predict_proba(sc.transform(Z[ev]))[:, 1]


def gbm(Z, yd, tr, ev):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0).fit(Z[tr], yd[tr]).predict_proba(Z[ev])[:, 1]


def bootstrap(pa, pb, yd, R, bloques, rng):
    """Bootstrap circular de BLQ barras dentro de cada bloque, mismos indices para los dos brazos: dAUC y dIC medios."""
    dA = np.zeros(NREP); dI = np.zeros(NREP)
    for B in bloques:
        e = np.arange(B['s'], B['s'] + LB); y, a, b, Re = yd[e], pa[e], pb[e], R[e]
        for k in range(NREP):
            ix = (rng.integers(0, LB, LB // BLQ)[:, None] + np.arange(BLQ)[None, :]).ravel() % LB
            dA[k] += auc_rapido(y[ix], b[ix]) - auc_rapido(y[ix], a[ix])
            dI[k] += np.corrcoef(b[ix], Re[ix])[0, 1] - np.corrcoef(a[ix], Re[ix])[0, 1]
    dA /= len(bloques); dI /= len(bloques)
    return {'dAUC_p025': float(np.percentile(dA, 2.5)), 'dAUC_p975': float(np.percentile(dA, 97.5)), 'p_unilateral': float((np.sum(dA <= 0) + 1) / (NREP + 1)),
            'dIC_p025': float(np.percentile(dI, 2.5)), 'dIC_p975': float(np.percentile(dI, 97.5))}


def nw_mco(y, X, lags=12):
    """MCO con error HAC de Newey-West (Bartlett)."""
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y; u = y - X @ b; G = X * u[:, None]; S = G.T @ G
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1); Gl = G[l:].T @ G[:-l]; S += w * (Gl + Gl.T)
    V = XtX @ S @ XtX; return b, np.sqrt(np.diag(V))


def evaluar_familia(nom, F, Z77, yd, R, bloques_ev, i_esc, rng, n):
    from indicadores62 import escalar
    i = np.arange(n); fin = np.isfinite(F).all(1); i0 = int(np.flatnonzero(fin)[0]) + 12
    Fe = escalar(F, fin & i_esc); res = {'i0': i0, 'filas_con_datos': int(fin.sum()), 'faltan_en_tramo': int((~fin[i0:]).sum()), 'brazos': {}}
    pred = {k: np.full(n, np.nan) for k in ('base_todo', 'base', 'fam', 'gbm_base', 'gbm_fam')}; plc = []
    perms = []
    for sd in range(5):
        r2 = np.random.default_rng(SEM + sd); nb = (n - i0 + BLQ - 1) // BLQ; orden = r2.permutation(nb)
        idx = np.concatenate([np.arange(i0 + b * BLQ, min(i0 + (b + 1) * BLQ, n)) for b in orden]); P = Fe.copy(); P[i0:] = Fe[idx]; perms.append(P)
    pl = [np.full(n, np.nan) for _ in perms]
    for B in bloques_ev:
        s = B['s']; ev = np.arange(s, s + LB); tr = np.arange(i0, s - 1); tr_todo = np.arange(1, s - 1); Zf = np.hstack([Z77, Fe])
        pred['base_todo'][ev] = logit(Z77, yd, tr_todo, ev); pred['base'][ev] = logit(Z77, yd, tr, ev); pred['fam'][ev] = logit(Zf, yd, tr, ev)
        pred['gbm_base'][ev] = gbm(Z77, yd, tr, ev); pred['gbm_fam'][ev] = gbm(Zf, yd, tr, ev)
        for k, P in enumerate(perms): pl[k][ev] = logit(np.hstack([Z77, P]), yd, tr, ev)
        recursos.vigilar('hl ' + nom); print(nom, 'bloque', s, 'RAM %.0f MB' % recursos.ram_mb(), flush=True)
    for k, v in pred.items(): res['brazos'][k] = metricas(v, yd, R, bloques_ev, 0.5)
    b, f = res['brazos']['base'], res['brazos']['fam']
    d = np.array(f['AUC_por_bloque']) - np.array(b['AUC_por_bloque'])
    dpl = [np.mean(np.array(metricas(p, yd, R, bloques_ev, 0.5)['AUC_por_bloque']) - np.array(b['AUC_por_bloque'])) for p in pl]
    res['dAUC_por_bloque'] = d.tolist(); res['dAUC'] = float(d.mean()); res['bloques_positivos'] = int((d > 0).sum())
    res['placebo_dAUC_semillas'] = [float(x) for x in dpl]; res['placebo_dAUC'] = float(np.mean(dpl))
    res['dIC'] = f['IC'] - b['IC']; res['dIC_winsor'] = f['IC_winsor'] - b['IC_winsor']; res['dAUC_pond_R'] = f['AUC_pond_R'] - b['AUC_pond_R']; res['dPnL_pb'] = f['PnL_pb'] - b['PnL_pb']
    res['GBM_dAUC'] = res['brazos']['gbm_fam']['AUC'] - res['brazos']['gbm_base']['AUC']
    res['bootstrap'] = bootstrap(pred['base'], pred['fam'], yd, R, bloques_ev, rng)
    return res, Fe


def main(serie, ind, salida):
    from e20e22_canales import canales
    from indicadores62 import U_p, escalar
    recursos.limitar(); t0 = time.time(); rng = np.random.default_rng(SEM)
    d = pd.read_csv(serie); r = np.nan_to_num(d.r.values.astype(np.float64)); n = len(r); C = d.t.values.astype(np.int64) + H2; i = np.arange(n)
    I62 = pd.read_csv(ind).values.astype(np.float64)
    yd = np.zeros(n, int); yd[:-1] = (r[1:] > 0); R = np.full(n, np.nan); R[:-1] = np.expm1(r[1:])
    sg = rsp.sigma_ex_ante(r); x = r / sg; yv = np.full(n, np.nan); yv[:-1] = r[1:] / sg[:-1]
    T = np.arange(1, n - 1); Z77 = np.zeros((n, 77)); Z77[T] = np.hstack([U_p(r, T, T0), canales(r, [5, 22, 60])[T], escalar(I62, i < T0)[T]])
    bl = [{'s': T0 + LB * j} for j in range(NB)]; res = {'familias': {}}
    M, infM = familia_M(C, x, 600_000); fin = np.isfinite(M[:, 0]) & (i < T0); mu, sd = M[fin, 0].mean(), M[fin, 0].std()
    M[:, 2] = np.tanh(x / 2) * (M[:, 0] - mu) / sd
    D, infD = familia_D(C, x); D[:, 5] = np.tanh(x / 2) * D[:, 0]
    res['datos'] = {'M': infM, 'D': infD}
    # regresion: la base con toda la historia en los 7 bloques debe ser IDENTICA al LOGIT de H-R (mismo Z77, mismas filas, C = 1)
    hr = json.load(open(os.path.join(AQUI, '..', '..', 'logs_cloud', 'hr', 'HR_btc_dev.json')))['brazos']['LOGIT']['AUC']
    res['familias']['M'], FeM = evaluar_familia('M', M, Z77, yd, R, bl, i < T0, rng, n)
    res['regresion_base_vs_HR'] = res['familias']['M']['brazos']['base_todo']['AUC'] - hr
    print('regresion base_todo - LOGIT H-R = %.2e' % res['regresion_base_vs_HR'], flush=True)
    res['familias']['D'], _ = evaluar_familia('D', D, Z77, yd, R, bl[3:], i < 25418, rng, n)
    # sensibilidad: metrics con tau <= C - 5 min (solo LOGIT, dAUC)
    M5m, _ = familia_M(C, x, 300_000); M5m[:, 2] = np.tanh(x / 2) * (M5m[:, 0] - mu) / sd
    fin5 = np.isfinite(M5m).all(1); i05 = int(np.flatnonzero(fin5)[0]) + 12; F5 = escalar(M5m, fin5 & (i < T0)); ds = []
    for B in bl:
        s = B['s']; ev = np.arange(s, s + LB); tr = np.arange(i05, s - 1)
        from sklearn.metrics import roc_auc_score
        ds.append(roc_auc_score(yd[ev], logit(np.hstack([Z77, F5]), yd, tr, ev)) - roc_auc_score(yd[ev], logit(Z77, yd, tr, ev)))
    res['familias']['M']['sensibilidad_C_menos_5m_dAUC'] = float(np.mean(ds))
    # compuertas y Holm
    p = {k: res['familias'][k]['bootstrap']['p_unilateral'] for k in ('M', 'D')}; o = sorted(p, key=p.get); holm = {}; acc = 0
    for r_, k in enumerate(o): acc = max(acc, min(1.0, p[k] * (len(o) - r_))); holm[k] = acc
    for k, nmin in (('M', 5), ('D', 3)):
        F_ = res['familias'][k]
        F_['compuertas'] = {'G1_dAUC>=0.005': F_['dAUC'] >= 0.005, 'G2_bloques': F_['bloques_positivos'] >= nmin, 'G3_placebo': abs(F_['placebo_dAUC']) < 0.002,
                            'G4_holm<0.05': holm[k] < 0.05, 'p_holm': holm[k]}
        F_['pasa'] = bool(all(v for kk, v in F_['compuertas'].items() if kk.startswith('G')))
    # prediccion teorica: interaccion x * z(dOI 2 h) sobre y = r_{t+1}/sigma_t
    z1 = (M[:, 0] - mu) / sd; ok = np.isfinite(z1) & np.isfinite(yv) & (i >= 1); teo = {}
    for nom_, msk in (('escala_<T0', ok & (i < T0)), ('bloques_0_6', ok & (i >= T0) & (i < T0 + NB * LB))):
        Xr = np.column_stack([np.ones(msk.sum()), x[msk], x[msk] * z1[msk]]); b_, se = nw_mco(yv[msk], Xr)
        cola = msk & (np.abs(x) > 1.5); cont = np.sign(x) * yv
        teo[nom_] = {'n': int(msk.sum()), 'b_x': float(b_[1]), 'b_interaccion': float(b_[2]), 't_interaccion': float(b_[2] / se[2]),
                     'cola_|x|>1.5_dOI>0': [float(np.mean(cont[cola & (z1 > 0)])), int((cola & (z1 > 0)).sum())],
                     'cola_|x|>1.5_dOI<0': [float(np.mean(cont[cola & (z1 < 0)])), int((cola & (z1 < 0)).sum())]}
    res['teoria_OI'] = teo; res['segundos'] = round(time.time() - t0); res['ram_mb'] = recursos.ram_mb()
    json.dump(res, open(salida, 'w'), indent=1, default=float)
    for k in ('M', 'D'):
        F_ = res['familias'][k]; print(k, 'dAUC %+.4f' % F_['dAUC'], 'bloques+', F_['bloques_positivos'], 'placebo %+.4f' % F_['placebo_dAUC'], 'IC95 [%+.4f, %+.4f]' % (F_['bootstrap']['dAUC_p025'], F_['bootstrap']['dAUC_p975']),
              'dIC %+.4f' % F_['dIC'], 'GBM %+.4f' % F_['GBM_dAUC'], 'pasa', F_['pasa'], F_['compuertas'])
    print(json.dumps(teo, indent=1)); print('sensibilidad M C-5m dAUC %+.4f' % res['familias']['M']['sensibilidad_C_menos_5m_dAUC'])


if __name__ == '__main__':
    main(*sys.argv[1:])
