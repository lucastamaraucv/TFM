"""H-L2H (cribado exploratorio, plans/PREREG_CLOUD_HL2H_LIBRO_TOQUE_HISTORICO.md): ¿el libro CERCA DEL TOQUE tiene informacion predictiva de la
direccion, y hasta que horizonte? Pedido del usuario (2026-10-14 02:13 UTC): «descarga todo este ano y ejecuta alguna tecnica estadistica para evaluar si
existe informacion predictiva; lo digo para no invertir tiempo innecesario». La unica historia GRATUITA del mejor nivel del libro es bookTicker de Binance
USD-M (data.binance.vision), del 2023-05-16 al 2024-03-30 (no hay 2025 ni 2026; comprobado en el listado S3 a las 02:14 UTC). Datos de DESARROLLO
(anteriores al 2026-09-26): no toca nada sellado.
Muestra: BTCUSDT, 1 de cada 2 dias del periodo (~160 dias). Cada zip se verifica con su .CHECKSUM (sha256), se resume a 1 minuto y se BORRA (solo queda el
resumen: ~1440 x 11 numeros por dia). RAM acotada leyendo el CSV por trozos.
Resumen por minuto (de todas las actualizaciones del mejor nivel): OFI del mejor nivel (Cont, Kukanov y Stoikov 2014) sumado, numero de actualizaciones,
profundidad media del mejor nivel (bq + aq), desequilibrio medio, diferencial medio y, al cierre del minuto, medio, desequilibrio, microprecio y diferencial.
Analisis (`analizar`, corregido por revisión r178: hacia delante con ventana creciente, filas comunes y bootstrap pareado de dias): para cada horizonte h en {1, 5, 15, 60, 120} min y cada minuto i (con i >= 60 e i + h dentro del dia), etiqueta y = 1[medio_{i+h} > medio_i]
(se descartan los empates). BASE = retornos pasados del medio a 1/5/15/60 min + volatilidad de 60 min. LIBRO = BASE + desequilibrio al cierre y medio de 1/5/15 min,
OFI normalizado por la profundidad a 1/5/15/60 min, microprecio menos medio y diferencial. Logistica (C = 1, estandarizada con el entrenamiento) con validacion
HACIA DELANTE: 5 bloques de dias contiguos; el bloque b (1..4) se predice con un modelo entrenado en los bloques < b (los dias estan separados, asi que ninguna
etiqueta cruza de un dia a otro). dAUC = AUC(LIBRO) - AUC(BASE) fuera de muestra; PLACEBO = BASE + rasgos del libro de OTRO dia (el siguiente de la lista) en el
mismo minuto; IC95 por bootstrap PAREADO de DIAS completos de prueba (2000 replicas, semilla 20261214). SENAL(h): IC95(dAUC_real) > 0 e IC95(dAUC_real - dAUC_placebo) > 0.
Uso: python hl2h_bookticker.py bajar [dir=E:/TS-LIF/logs_cloud/hl2h] [simbolo=BTCUSDT]      (reanudable: salta los dias ya resumidos)
     python hl2h_bookticker.py analizar [dir] [simbolo]
     python hl2h_bookticker.py prueba                                                    (controles sinteticos del OFI, la causalidad y el AUC)"""
import hashlib, io, json, os, shutil, sys, time, zipfile
from datetime import date, timedelta
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import recursos                                                                           # antes que numpy
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import numpy as np, pandas as pd
import requests

BASE_URL = 'https://data.binance.vision/data/futures/um/daily/bookTicker'
TMP = RAIZ + '/datos_cloud/raw/futures/bookTicker_tmp'; DIR = RAIZ + '/logs_cloud/hl2h'
DESDE, HASTA, CADA = date(2023, 5, 16), date(2024, 3, 30), 2
HORIZ, SEM, NREP, NBLOQ = (1, 5, 15, 60, 120), 20261214, 2000, 5
SALTO = ((60, 5), (120, 5))      # DESCRIPTIVO (anadido antes de analizar): y = signo(medio_{i+h} - medio_{i+5}); separa la informacion persistente del arrastre del 1.er minuto
MIN_LIBRE_E_GB = 25
COLS_MIN = ('ofi', 'n', 'prof_media', 'imb_media', 'spread_media', 'mid_cierre', 'imb_cierre', 'micro_cierre', 'spread_cierre')


class DiaDefectuoso(Exception):
    """Archivo con tiempos que retroceden (p. ej. 2023-11-22: 23,8 M de filas, el doble, con 5,5 M de retrocesos de hasta 19 h: copias intercaladas).
    Regla declarada ANTES de analizar (2026-10-14 03:20 UTC): el dia se marca DEFECTUOSO y se excluye; se informa cuantos."""


def dias():
    d, out = DESDE, []
    while d <= HASTA: out.append(d); d += timedelta(days=CADA)
    return out


def ofi_incrementos(bp, bq, ap, aq, prev):
    """e_n = 1[Pb_n >= Pb_{n-1}] qb_n - 1[Pb_n <= Pb_{n-1}] qb_{n-1} - 1[Pa_n <= Pa_{n-1}] qa_n + 1[Pa_n >= Pa_{n-1}] qa_{n-1}.
    Atribuida a Cont, Kukanov y Stoikov 2014 DE MEMORIA: ese articulo NO esta en la biblioteca (no verificado). Verificado en el PDF de Kolm, Turiel y Westray 2021
    (teorias_pdfs/ssrn-3900141.pdf, ec. 2-3, p. 7): variante que, cuando el mejor precio se aleja, resta el volumen ACTUAL (-v_t) en vez del anterior (-v_{t-1});
    en precio igual o que se acerca, ambas coinciden. Se mantiene esta forma (declarado el 2026-10-14 03:28 UTC, antes de analizar)."""
    pbp = np.concatenate([[prev[0]], bp[:-1]]); qbp = np.concatenate([[prev[1]], bq[:-1]]); pap = np.concatenate([[prev[2]], ap[:-1]]); qap = np.concatenate([[prev[3]], aq[:-1]])
    e = np.where(bp >= pbp, bq, 0.0) - np.where(bp <= pbp, qbp, 0.0) - np.where(ap <= pap, aq, 0.0) + np.where(ap >= pap, qap, 0.0)
    if np.isnan(prev[0]): e[0] = 0.0                                                       # primera actualizacion del dia: sin anterior
    return e


def resumir_csv(fuente, t0_ms):
    """Resumen por minuto de un dia de bookTicker (fuente: objeto de archivo del CSV). Devuelve dict de arrays [1440]."""
    acc = {k: np.zeros(1440) for k in ('ofi', 'n', 'prof', 'imb', 'spread')}; cierre = {k: np.full(1440, np.nan) for k in ('mid', 'imb', 'micro', 'spread')}
    prev = (np.nan,) * 4; ult_t = -1
    for ch in pd.read_csv(fuente, usecols=['update_id', 'best_bid_price', 'best_bid_qty', 'best_ask_price', 'best_ask_qty', 'transaction_time'], chunksize=2_000_000,
                          dtype={'update_id': np.int64, 'best_bid_price': np.float64, 'best_bid_qty': np.float64, 'best_ask_price': np.float64, 'best_ask_qty': np.float64, 'transaction_time': np.int64}):
        t = ch['transaction_time'].to_numpy()
        if t[0] < ult_t or (np.diff(t) < 0).any(): raise DiaDefectuoso('tiempos no crecientes')
        bp, bq, ap, aq = (ch[c].to_numpy() for c in ('best_bid_price', 'best_bid_qty', 'best_ask_price', 'best_ask_qty'))
        ok = (bp < ap) & (bq > 0) & (aq > 0); m = (t - t0_ms) // 60000; ok &= (m >= 0) & (m < 1440)
        e = ofi_incrementos(bp, bq, ap, aq, prev); prev = (bp[-1], bq[-1], ap[-1], aq[-1]); ult_t = t[-1]
        bp, bq, ap, aq, e, m = bp[ok], bq[ok], ap[ok], aq[ok], e[ok], m[ok]
        mid = (bp + ap) / 2; imb = (bq - aq) / (bq + aq); spr = (ap - bp) / mid * 1e4; mic = ((ap * bq + bp * aq) / (bq + aq) - mid) / mid * 1e4
        np.add.at(acc['ofi'], m, e); np.add.at(acc['n'], m, 1); np.add.at(acc['prof'], m, bq + aq); np.add.at(acc['imb'], m, imb); np.add.at(acc['spread'], m, spr)
        u = np.flatnonzero(np.r_[m[1:] != m[:-1], True])                                      # ultima actualizacion de cada minuto del trozo
        cierre['mid'][m[u]], cierre['imb'][m[u]], cierre['micro'][m[u]], cierre['spread'][m[u]] = mid[u], imb[u], mic[u], spr[u]
    n = np.maximum(acc['n'], 1)
    return {'ofi': acc['ofi'], 'n': acc['n'], 'prof_media': acc['prof'] / n, 'imb_media': acc['imb'] / n, 'spread_media': acc['spread'] / n,
            'mid_cierre': cierre['mid'], 'imb_cierre': cierre['imb'], 'micro_cierre': cierre['micro'], 'spread_cierre': cierre['spread']}


def bajar(d=DIR, sim='BTCUSDT'):
    recursos.limitar(); os.makedirs(os.path.join(d, sim), exist_ok=True); os.makedirs(TMP, exist_ok=True); ses = requests.Session()
    for dd in dias():
        f = os.path.join(d, sim, f'{dd}.npz'); fdef = os.path.join(d, sim, f'{dd}.defectuoso')
        if os.path.exists(f) or os.path.exists(fdef): continue
        if shutil.disk_usage(RAIZ).free / 2 ** 30 < MIN_LIBRE_E_GB: print('ALERTA_DISCO_E: paro', flush=True); sys.exit(3)
        nom = f'{sim}-bookTicker-{dd}.zip'; t0 = time.time()
        try:
            z = ses.get(f'{BASE_URL}/{sim}/{nom}', timeout=600); z.raise_for_status(); chk = ses.get(f'{BASE_URL}/{sim}/{nom}.CHECKSUM', timeout=60).text.split()[0]
        except Exception as e: print('FALTA', dd, type(e).__name__, flush=True); continue
        sha = hashlib.sha256(z.content).hexdigest(); assert sha == chk, f'sha256 distinto en {nom}'
        try:
            with zipfile.ZipFile(io.BytesIO(z.content)) as zz, zz.open(zz.namelist()[0]) as h:
                t0_ms = int(pd.Timestamp(dd, tz='UTC').value // 10 ** 6); r = resumir_csv(h, t0_ms)
        except DiaDefectuoso as e:
            open(fdef, 'w').write(f'{e} sha256 {sha}' + chr(10)); print('DEFECTUOSO', dd, e, flush=True); del z; continue
        del z
        np.savez(f, **r, sha256=sha, dia=str(dd)); print(dd, 'min_vacios', int((r['n'] == 0).sum()), 'act', int(r['n'].sum()), f'{time.time() - t0:.0f}s RAM {recursos.ram_mb():.0f} MB', flush=True)
        recursos.vigilar(str(dd))
    print('FIN_BAJAR', flush=True)


def auc(y, p):
    o = np.argsort(p, kind='mergesort'); r = np.empty(len(p)); ps = p[o]; i = 0
    while i < len(ps):                                                                     # rangos medios con empates
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_rapido(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def rasgos_dia(r, h, libro_de=None, filtrar=True, salto=0):
    """Filas i = 60 .. 1439 - h con medio definido; rasgos causales (minutos <= i). libro_de: otro dia para el PLACEBO de los rasgos del libro."""
    mid = r['mid_cierre']; lm = np.log(mid); ret1 = np.r_[np.nan, np.diff(lm)]
    L = r if libro_de is None else libro_de
    cs = lambda x, k: pd.Series(x).rolling(k, min_periods=k).sum().to_numpy()
    cm = lambda x, k: pd.Series(x).rolling(k, min_periods=k).mean().to_numpy()
    i = np.arange(60, 1440 - h)
    base = [lm[i] - lm[i - k] for k in (1, 5, 15, 60)] + [pd.Series(ret1).rolling(60, min_periods=60).std().to_numpy()[i]]
    prof = np.maximum(L['prof_media'], 1e-12)
    libro = [L['imb_cierre'][i]] + [cm(L['imb_media'], k)[i] for k in (1, 5, 15)] + [cs(L['ofi'], k)[i] / cm(prof, k)[i] for k in (1, 5, 15, 60)] + [L['micro_cierre'][i], L['spread_cierre'][i]]
    y = lm[i + h] - lm[i + salto]
    X = np.column_stack(base + libro)
    if not filtrar: return X, y, len(base)
    ok = np.isfinite(X).all(1) & np.isfinite(y) & (y != 0)
    return X[ok], (y[ok] > 0).astype(int), len(base)


def analizar(d=DIR, sim='BTCUSDT'):
    """revisión r178: evaluacion HACIA DELANTE (ventana creciente: bloque b se predice con los bloques < b; el bloque 0 solo entrena), las MISMAS filas para
    BASE, LIBRO y PLACEBO, y bootstrap PAREADO de DIAS completos de prueba. SENAL(h): IC95 de dAUC_real > 0 e IC95 de (dAUC_real - dAUC_placebo) > 0."""
    recursos.limitar()
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fs = sorted(os.path.join(d, sim, x) for x in os.listdir(os.path.join(d, sim)) if x.endswith('.npz')); R = [dict(np.load(f)) for f in fs]
    nd = len(R); bloque = np.arange(nd) * NBLOQ // nd; g = np.random.default_rng(SEM)
    res = {'simbolo': sim, 'n_dias': nd, 'dias': [str(x['dia']) for x in R], 'evaluacion': 'hacia delante, ventana creciente por 5 bloques de dias contiguos', 'horizontes': {}}
    for h, sl in [(h, 0) for h in HORIZ] + list(SALTO):
        D = []
        for j in range(nd):
            Xr, y, nb = rasgos_dia(R[j], h, filtrar=False, salto=sl); Xp, _, _ = rasgos_dia(R[j], h, R[(j + 1) % nd], filtrar=False, salto=sl)
            ok = np.isfinite(Xr).all(1) & np.isfinite(Xp).all(1) & np.isfinite(y) & (y != 0); D.append((Xr[ok], Xp[ok], (y[ok] > 0).astype(int)))
        P = {k: [] for k in ('BASE', 'LIBRO', 'PLACEBO')}; Y = []
        for b in range(1, NBLOQ):
            tr = [j for j in range(nd) if bloque[j] < b]; te = [j for j in range(nd) if bloque[j] == b]; ytr = np.concatenate([D[j][2] for j in tr])
            for nom, k, cols in (('BASE', 0, slice(0, nb)), ('LIBRO', 0, slice(None)), ('PLACEBO', 1, slice(None))):
                Xtr = np.vstack([D[j][k][:, cols] for j in tr]); sc = StandardScaler().fit(Xtr); m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr), ytr)
                for j in te: P[nom].append(m.predict_proba(sc.transform(D[j][k][:, cols]))[:, 1])
            for j in te: Y.append(D[j][2])
        def tres(s):
            y_ = np.concatenate([Y[k] for k in s]); a = {nom: auc_rapido(y_, np.concatenate([P[nom][k] for k in s])) for nom in P}
            return a['LIBRO'] - a['BASE'], a['PLACEBO'] - a['BASE'], a
        dr, dp, A = tres(range(len(Y))); bs = np.array([tres(g.integers(0, len(Y), len(Y)))[:2] for _ in range(NREP)])
        ic = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
        out = {'AUC': A, 'dAUC_real': dr, 'ic95_real': ic(bs[:, 0]), 'dAUC_placebo': dp, 'ic95_placebo': ic(bs[:, 1]), 'real_menos_placebo': dr - dp,
               'ic95_real_menos_placebo': ic(bs[:, 0] - bs[:, 1]), 'n_dias_prueba': len(Y), 'n_filas_prueba': int(sum(len(v) for v in Y))}
        out['SENAL'] = bool(out['ic95_real'][0] > 0 and out['ic95_real_menos_placebo'][0] > 0)
        q = lambda v: [float(np.quantile(v, 0.0125)), float(np.quantile(v, 0.9875))]                         # revisión r179: Bonferroni entre las 2 decisiones h = 60/120
        out['ic975_real'], out['ic975_real_menos_placebo'] = q(bs[:, 0]), q(bs[:, 0] - bs[:, 1])
        out['SENAL_bonferroni2'] = bool(out['ic975_real'][0] > 0 and out['ic975_real_menos_placebo'][0] > 0); clave = str(h) if sl == 0 else f'{h}_salto{sl}_descriptivo'
        res['horizontes'][clave] = out; print(sim, 'h', clave, json.dumps(out), flush=True); recursos.vigilar(f'h {clave}')
    s = {h: res['horizontes'][str(h)]['SENAL'] for h in HORIZ}; sb = {h: res['horizontes'][str(h)]['SENAL_bonferroni2'] for h in (60, 120)}
    sal = {h: res['horizontes'][f'{h}_salto5_descriptivo']['SENAL'] for h in (60, 120)}
    res['VEREDICTO'] = {'SENAL_por_horizonte_95_descriptivo': s, 'SENAL_60_120_bonferroni2': sb, 'SENAL_con_salto5_descriptivo': sal, 'SENAL_A_1H_O_MAS': bool(sb[60] or sb[120]),
                        'nota_salto': 'SENAL sin salto y no con salto = compatible con que la informacion se concentre en los primeros 5 min (revisión r179); no demuestra «solo microestructura»',
                        'lectura': ('con ESTOS rasgos y ESTA muestra, el libro cerca del toque anade informacion de direccion a >= 1 h: justifica la etapa B (pre-registro nuevo)'
                                    if (sb[60] or sb[120]) else 'con ESTOS rasgos y ESTA muestra (BTC 2023-24), sin informacion de direccion detectable a >= 1 h: decision practica = '
                                    'cerrar ESTA configuracion exploratoria; el libro solo para la ejecucion (maker); no invertir en rasgos L2 para la vela de 2 h o de manana. No demuestra que no exista otra senal a 2 h (revisión r178-r179)')}
    json.dump(res, open(os.path.join(d, f'HL2H_{sim}.json'), 'w'), indent=1); print('VEREDICTO', json.dumps(res['VEREDICTO']), flush=True); print('FIN_HL2H', flush=True)


def prueba():
    """(a) OFI de CKS en casos a mano; (b) resumir_csv con un CSV sintetico; (c) causalidad: alterar minutos > i no cambia los rasgos de i; (d) auc_rapido == auc."""
    e = ofi_incrementos(np.array([10., 10., 11., 11.]), np.array([5., 7., 2., 2.]), np.array([12., 12., 12., 11.5]), np.array([3., 3., 1., 4.]), (10., 5., 12., 3.))
    print('OFI a mano', e.tolist())
    # fila 1: bid igual 5->5 (0), ask igual 3->3 (0) -> 0 | fila 2: bid igual 5->7 (+2) -> 2 | fila 3: bid sube (+2), ask igual 3->1 (-1+3 = +2) -> 4 | fila 4: ask baja (-4) -> -4
    assert e.tolist() == [0.0, 2.0, 4.0, -4.0], e
    g = np.random.default_rng(0); n = 200_000; t = np.sort(g.integers(0, 86_400_000, n)); mid = 30000 + np.cumsum(g.normal(0, 0.5, n)); sp = 0.1
    csv = pd.DataFrame({'update_id': np.arange(n), 'best_bid_price': np.round(mid - sp / 2, 1), 'best_bid_qty': g.uniform(0.1, 5, n), 'best_ask_price': np.round(mid - sp / 2, 1) + sp,
                        'best_ask_qty': g.uniform(0.1, 5, n), 'transaction_time': t, 'event_time': t + 5}).to_csv(index=False)
    r = resumir_csv(io.StringIO(csv), 0); print('resumen sintetico: minutos con datos', int((r['n'] > 0).sum()), 'actualizaciones', int(r['n'].sum()), '== n', int(r['n'].sum()) == n)
    r2 = {k: v.copy() for k, v in r.items()}; i0 = 700
    for k in r2:
        if k != 'n': r2[k][i0 + 1:] = r2[k][i0 + 1:] * 1.37 + 0.11
    X1, _, _ = rasgos_dia(r, 1, filtrar=False); X2, _, _ = rasgos_dia(r2, 1, filtrar=False); fila = i0 - 60
    print('causalidad: rasgos del minuto', i0, 'iguales tras alterar el futuro:', bool(np.allclose(X1[fila], X2[fila], equal_nan=True)), '| y alterar el pasado SI los cambia:', not np.allclose(X1[fila + 2], X2[fila + 2], equal_nan=True))
    y = g.integers(0, 2, 5000); p = np.round(g.normal(y * 0.2, 1), 1); print('auc_rapido == auc:', abs(auc_rapido(y, p) - auc(y, p)) < 1e-12)


if __name__ == '__main__':
    acc = sys.argv[1]; arg = sys.argv[2:]
    if acc == 'bajar': bajar(*arg)
    elif acc == 'analizar': analizar(*arg)
    elif acc == 'prueba': prueba()
