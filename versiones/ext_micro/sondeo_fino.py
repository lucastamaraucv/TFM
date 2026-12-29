"""Sondeo 4: ¿hay informacion a menos de 100 ms? Submuestra: 45 dias de entrenamiento y los 15 de desarrollo. Rasgos de los ultimos 5, 10, 20 y 50 ms (libro y operaciones) y tiempo desde el ultimo suceso. Arboles: G2 frente a G2 + fino, y G2 + fino con 20 ms de retraso. Solo dias <= 10/12/2023."""
import sys, os, json, time; sys.path.insert(0, 'C:/tscmp/ext_micro')
import numpy as np, numba as nb, construir_micro as M
F = 'C:/datos_tslif/micro_prep/fino_sub'; VEN = (5, 10, 20, 50)


@nb.njit(cache=True)
def fila(t, bp, bq, ap, aq, tt, tq, tm, T, ven, out):
    n, m = len(t), len(tt)
    for r in range(len(T)):
        e = T[r]; i = np.searchsorted(t, e) - 1; j = np.searchsorted(tt, e) - 1; o = 0
        for w in ven:
            ofi = 0.; na = 0; dm = 0.; vb = vs = 0.; k = i
            while k > 0 and t[k] >= e - w:
                x = 0.
                if bp[k] >= bp[k-1]: x += bq[k]
                if bp[k] <= bp[k-1]: x -= bq[k-1]
                if ap[k] <= ap[k-1]: x -= aq[k]
                if ap[k] >= ap[k-1]: x += aq[k-1]
                ofi += x; na += 1; dm += bp[k] + ap[k] - bp[k-1] - ap[k-1]; k -= 1
            q = j
            while q >= 0 and tt[q] >= e - w:
                if tm[q] > .5: vs += tq[q]
                else: vb += tq[q]
                q -= 1
            out[r, o] = np.sign(ofi)*np.log1p(abs(ofi)/.1); out[r, o+1] = na; out[r, o+2] = dm; out[r, o+3] = np.sign(vb - vs)*np.log1p(abs(vb - vs)/.01); out[r, o+4] = np.log1p((vb + vs)/.01); o += 5
        out[r, o] = np.log1p(e - t[i]) if i >= 0 else 12.; out[r, o+1] = np.log1p(e - tt[j]) if j >= 0 else 12.; out[r, o+2] = (1. - 2.*tm[j]) if j >= 0 else 0.


def dia(a):
    dd, g, ret = a; t0 = int(np.datetime64(dd).astype('datetime64[ms]').astype(np.int64)); b = M.tabla(f'{M.RAW}/bookTicker/BTCUSDT/BTCUSDT-bookTicker-{dd}.zip', 6); t = b[:, 5] - t0; ok = (b[:, 3] > b[:, 1]) & (b[:, 2] > 0) & (b[:, 4] > 0) & (t >= 0) & (t < 86_400_000); b = b[ok]; t = t[ok]; x = M.tabla(f'{M.RAW}/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{dd}.zip', 7); s = np.argsort(x[:, 5], kind='stable'); R = []
    for r in ret: o = np.zeros((len(g), 23), np.float32); fila(t, np.rint(b[:, 1]*10), b[:, 2], np.rint(b[:, 3]*10), b[:, 4], x[s, 5] - t0, x[s, 2], x[s, 6], 1000.*g - r, np.array(VEN, float), o); R.append(o)
    return dd, R


if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time(); z = np.load('C:/datos_tslif/micro_prep/sondeo_mat.npz'); q = np.load('C:/datos_tslif/micro_prep/filas.npz', allow_pickle=True); kf, dd, nom = q['kf'], q['dd'], q['nom']; ft, fv = z['ft'], z['fv']; dt = np.unique(dd[ft]); dt = dt[-45:]; mt = np.isin(dd[ft], dt); f = np.r_[ft[mt], fv]; g = (kf[f] - dd[f].astype(np.int64)*864_001)//10; D_ = np.unique(dd[f]); assert max(nom[D_]) <= '2023-12-10'
    out = np.empty((2, len(f), 23), np.float32); idx = {str(nom[d]): np.flatnonzero(dd[f] == d) for d in D_}
    with Pool(4) as p:
        for d, R in p.imap_unordered(dia, [(k, g[i], (0, 20)) for k, i in idx.items()]): out[0, idx[d]], out[1, idx[d]] = R
    print('fino', len(f), int(mt.sum()), round(time.time() - t0), 's', flush=True); nt = int(mt.sum())
    from sklearn.ensemble import HistGradientBoostingClassifier as H; import datos_micro, tia1s_modelo as TM
    A = np.vstack([np.hstack([z['Bt'][mt], z['Rt'][mt]]), np.hstack([z['Bv'], z['Rv']])]); yt, yv, dv, r = z['yt'][mt], z['yv'], z['dv'], {}
    for c, X in (('G2', A), ('G2+fino', np.hstack([A, out[0]])), ('G2+fino con 20 ms de retraso', np.hstack([A, out[1]]))):
        m = H(max_iter=150, max_leaf_nodes=31, learning_rate=.08, min_samples_leaf=100, early_stopping=False, random_state=0).fit(X[:nt], yt); p_ = m.predict_proba(X[nt:])[:, 1]; r[c] = {'auc': float(TM.auc(yv, p_)), 'dias': [float(TM.auc(yv[dv == d], p_[dv == d])) for d in np.unique(dv)]}; print(c, round(r[c]['auc'], 5), 'dias a favor sobre G2', np.mean(np.array(r[c]['dias']) > np.array(r['G2']['dias'])), round(time.time() - t0), 's', flush=True)
    json.dump(r, open('C:/tscmp/out/ext_micro/SONDEO_FINO.json', 'w'))
