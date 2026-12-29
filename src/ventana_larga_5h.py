"""VENTANA LARGA DE 5 HORAS v3 (cribado de informacion, solo desarrollo; NO abre la prueba). Reglas congeladas: C:/tscmp/out/DISENO_VENTANA_LARGA_5H.md (SHA-256 en PREREG_VENTANA_LARGA_5H_REGLAS_SHA256.txt)
Secuencia = tokens largos (media de los 10 rasgos por minuto de calendario, 300 tokens de 1 min [tau-300, tau), o 60 de 5 min con medias ponderadas por segundos observados) + 32 pasos finos; 12 canales
(10 valores + indicador largo(1)/fino(0) + cobertura). F = T - 31 s (primer segundo de la ventana fina); tau = floor(F al minuto); el final del ultimo minuto usado es <= F.
Variantes: con = valores reales; sin = SOLO los 10 valores largos a cero (indicador y cobertura reales); rezag = valores de exactamente 24 h de reloj antes (1440 min).
Poblacion unica: candidatas con cobertura >= 0,5 en la ventana de 5 h Y en la de 5 h situada 24 h antes.
Desarrollo (2023-12-12..2024-01-13): dias con filas elegibles, primera mitad = dias de PARADA (8 192 filas fijas, punto de control por BCE), segunda mitad = dias de PUNTUACION (AUC y decision).
Modos: preparar | humo <LSTM|GRU> <sin|con|rezag> [hilos] | entrenar <LSTM|GRU> <sin|con|rezag> [hilos] | et [hilos] | resumen
Variable de entorno BLOQUE_MIN=1 (por defecto) o 5 (regla de respaldo por coste)."""
import sys, os, json, time, glob, hashlib, warnings
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch, torch.nn.functional as F
import comparadores as CP, tia1s_modelo as TM, tialif_2h as T2
from sklearn.metrics import roc_auc_score

T = 32; NTOK = 300; LAG_MIN = 1440; COB_MIN = 0.5; NC = 12; SEM = 20261022; SEM_PUNT = 20261202; N_PARADA = 8192; N_PUNT_MAX = 100_000
BLQ = int(os.environ.get('BLOQUE_MIN', '1')); assert BLQ in (1, 5); SUF = '' if BLQ == 1 else '_b5'; NT = NTOK // BLQ
OUT = 'C:/tscmp/out/ventana5h'; OUT_HUMO = 'C:/tscmp/out/ventana5h_humo'
CORTE_ENTR, VAL_DESDE, VAL_HASTA, TEST_DESDE = '2023-12-10', '2023-12-12', '2024-01-13', '2024-01-15'
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()


def cargar_todo():
    TM.DIR_NPZ = 'C:/datos_tslif/seg_fase0'; pares = TM._npz_lista(); Dp = TM._npz_cargar(pares)
    TM.DIR_NPZ = 'C:/datos_tslif/seg_impares'; imp = sorted(os.path.basename(f)[:10] for f in glob.glob('C:/datos_tslif/seg_impares/*.npz')); Di = TM._npz_cargar(imp)
    D = {k: np.concatenate([Dp[k], Di[k]]) for k in ('t_ms', 'dia', 'X', 'd1', 'valido1')}
    ajeno = (D['t_ms'] // 86_400_000) != D['dia'].astype('datetime64[D]').astype(np.int64)
    o = np.lexsort((ajeno, D['t_ms'])); D = {k: v[o] for k, v in D.items()}; unico = np.r_[True, np.diff(D['t_ms']) > 0]; D = {k: v[unico] for k, v in D.items()}
    assert len(pares) == 146 and len(imp) == 145
    X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
    nom = np.array([str(n)[:10] for n in S['nombres']]); cand = S['ok'] & S['lab']; dd = S['dcod']
    tr = np.flatnonzero(nom <= CORTE_ENTR); va = np.flatnonzero((nom >= VAL_DESDE) & (nom <= VAL_HASTA)); te = np.flatnonzero(nom >= TEST_DESDE)
    return X, S, nom, cand, dd, tr, va, te


def tablas(t, X, m0, tam):
    """Tablas densas por minuto de calendario (indice = minuto - m0): suma de valores finitos, n de finitos por rasgo y segundos observados. Huecos = ceros (cobertura 0)."""
    m = t // 60_000; mins, ini, n = np.unique(m, return_index=True, return_counts=True)
    Sd = np.zeros((tam, 10), np.float64); Cd = np.zeros((tam, 10), np.int32); Nd = np.zeros(tam, np.int32)
    for j in range(10):
        v = X[:, j].astype(np.float64); fin = np.isfinite(v)
        Sd[mins - m0, j] = np.add.reduceat(np.where(fin, v, 0.0), ini); Cd[mins - m0, j] = np.add.reduceat(fin.astype(np.int64), ini)
    Nd[mins - m0] = n; return Sd, Cd, Nd, mins, ini


def larga_escalada(Tb, esc, tau_arr, lag=0, blq=BLQ, sin=False):
    """[B, NTOK/blq, 12]: tokens de bloques de blq minutos en [tau-lag-300, tau-lag); media ponderada por segundos observados; escalada con el escalador congelado."""
    Sd, Cd, Nd, m0 = Tb; mu, sd = esc; nt = NTOK // blq; tau_arr = np.asarray(tau_arr, np.int64)
    k = (tau_arr - lag - NTOK - m0)[:, None, None] + (np.arange(nt) * blq)[None, :, None] + np.arange(blq)[None, None, :]
    s = Sd[k].sum(2); c = Cd[k].sum(2); n = Nd[k].sum(2)
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan); z = np.nan_to_num(np.clip((mean - mu) / sd, -TM.CLIP_Z, TM.CLIP_Z), nan=0.0)
    out = np.zeros((len(tau_arr), nt, NC), np.float32)
    if not sin: out[..., :10] = z
    out[..., 10] = 1.0; out[..., 11] = n / (60.0 * blq); return out


def escalador_largo(Sd, Cd, dia_d, tr):
    """Media y desviacion de las medias por minuto de los minutos UNICOS del tramo de entrenamiento (ignorando huecos y no finitos)."""
    mv = np.where(Cd > 0, Sd / np.maximum(Cd, 1), np.nan)[np.isin(dia_d, tr)]
    mu = np.nanmean(mv, 0); sd = np.nanstd(mv, 0); mu = np.where(np.isfinite(mu), mu, 0.0); sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0); return mu, sd


def preparar():
    X, S, nom, cand, dd, tr, va, te = cargar_todo(); t = S['t']; Fms = t - 31_000; tau = Fms // 60_000
    assert (tau * 60_000 <= Fms).all() and (Fms - tau * 60_000 < 60_000).all(), 'el final del ultimo minuto usado debe ser <= F'
    m_ini = int(t[0] // 60_000); m_fin = int(t[-1] // 60_000); m0 = m_ini - NTOK - LAG_MIN - 120; tam = m_fin - m0 + 3
    Sd, Cd, Nd, mins, ini = tablas(t, X, m0, tam); dia_d = np.full(tam, -1, np.int32); dia_d[mins - m0] = dd[ini]
    cs = np.concatenate([[0], np.cumsum(Nd, dtype=np.int64)])                           # cs[i] = segundos observados en los minutos < m0 + i
    cob = lambda desde, hasta: (cs[hasta - m0] - cs[desde - m0]) / (60.0 * NTOK)
    cob5 = cob(tau - NTOK, tau); cob5l = cob(tau - NTOK - LAG_MIN, tau - LAG_MIN); eleg = cand & (cob5 >= COB_MIN) & (cob5l >= COB_MIN); esc = escalador_largo(Sd, Cd, dia_d, tr)
    return dict(X=X, S=S, nom=nom, cand=cand, dd=dd, tr=tr, va=va, te=te, t=t, Fms=Fms, tau=tau, Sd=Sd, Cd=Cd, Nd=Nd, m0=m0, tam=tam, cob5=cob5, cob5l=cob5l, eleg=eleg, esc=esc, dia_d=dia_d)


def filas_por_tramo(P):
    """Listados congelados: entrenamiento (todas las elegibles), parada (8 192 fijas) y puntuacion (todas o 100 000 fijas), dias de desarrollo partidos por mitad cronologica."""
    dd, eleg, nom, va, tr, Y = P['dd'], P['eleg'], P['nom'], P['va'], P['tr'], P['S']['Y']
    f_tr = np.flatnonzero(eleg & np.isin(dd, tr)); dias_con = [d for d in va if (eleg & (dd == d)).any()]; nh = len(dias_con) // 2; d_par, d_pun = dias_con[:nh], dias_con[nh:]
    f_par_todas = np.flatnonzero(eleg & np.isin(dd, d_par)); f_pun_todas = np.flatnonzero(eleg & np.isin(dd, d_pun))
    f_par = np.sort(np.random.default_rng(SEM).choice(f_par_todas, min(N_PARADA, len(f_par_todas)), replace=False))
    f_pun = f_pun_todas if len(f_pun_todas) <= N_PUNT_MAX else np.sort(np.random.default_rng(SEM_PUNT).choice(f_pun_todas, N_PUNT_MAX, replace=False))
    return f_tr, f_par, f_pun, d_par, d_pun, len(f_par_todas), len(f_pun_todas)


def auditar(P, n=6):
    """Causalidad malla -> tokens: truncar la malla en F (filas con t <= F), escalador congelado, recalcular los tokens (1 y 5 min, reales y rezag) -> diferencia 0; coberturas acumuladas = directas."""
    t, X, tau, Fms, esc = P['t'], P['X'], P['tau'], P['Fms'], P['esc']; rng = np.random.default_rng(7); res = {'marcas': n, 'dif_max_tokens': 0.0, 'dif_max_cobertura_elegibilidad': 0.0}
    for i in rng.choice(np.flatnonzero(P['eleg']), n, replace=False):
        e = int(np.searchsorted(t, Fms[i], 'right')); S2, C2, N2, _, _ = tablas(t[:e], X[:e], P['m0'], P['tam']); Tb1 = (P['Sd'], P['Cd'], P['Nd'], P['m0']); Tb2 = (S2, C2, N2, P['m0'])
        for blq in (1, 5):
            for lag in (0, LAG_MIN):
                a = larga_escalada(Tb1, esc, [tau[i]], lag, blq); b = larga_escalada(Tb2, esc, [tau[i]], lag, blq); res['dif_max_tokens'] = max(res['dif_max_tokens'], float(np.abs(a - b).max()))
        for lag, ref in ((0, P['cob5'][i]), (LAG_MIN, P['cob5l'][i])):
            d_ = N2[tau[i] - lag - NTOK - P['m0']:tau[i] - lag - P['m0']].sum() / (60.0 * NTOK); res['dif_max_cobertura_elegibilidad'] = max(res['dif_max_cobertura_elegibilidad'], float(abs(d_ - ref)))
    marg = (Fms - tau * 60_000) / 1000.0
    res.update(final_ultimo_minuto_menor_igual_F_en_todas_las_filas=bool((tau * 60_000 <= Fms).all()), F_menos_final_minimo_s=float(marg.min()), F_menos_final_maximo_s=float(marg.max()),
               rezag_desplazamiento_min=LAG_MIN, ok=bool(res['dif_max_tokens'] == 0.0 and res['dif_max_cobertura_elegibilidad'] == 0.0 and (tau * 60_000 <= Fms).all()))
    return res


if sys.argv[1] == 'preparar':
    os.makedirs(OUT, exist_ok=True); P = preparar(); aud = auditar(P); dd, cand, Y = P['dd'], P['cand'], P['S']['Y']; f_tr, f_par, f_pun, d_par, d_pun, n_par_tod, n_pun_tod = filas_por_tramo(P)
    arch = {}
    for nombre, arr in (('filas_entrenamiento', f_tr), ('filas_parada', f_par), ('filas_puntuacion', f_pun)):
        np.save(f'{OUT}/{nombre}.npy', arr); arch[nombre] = {'archivo': f'{nombre}.npy', 'filas': int(len(arr)), 'positivos': int(Y[arr].sum()), 'dias': int(len(np.unique(dd[arr]))), 'sha256': sha(f'{OUT}/{nombre}.npy')}
    np.save(f'{OUT}/y_puntuacion.npy', Y[f_pun]); np.save(f'{OUT}/dias_puntuacion.npy', dd[f_pun])
    man = {'filas_total': int(len(P['t'])), 'auditoria_causalidad_malla_a_tokens': aud, 'tramos': {}, 'listados': arch, 'dias_parada': [P['nom'][d] for d in d_par], 'dias_puntuacion': [P['nom'][d] for d in d_pun],
           'parada_filas_disponibles': n_par_tod, 'puntuacion_filas_disponibles': n_pun_tod, 'escalador_largo_mu': P['esc'][0].tolist(), 'escalador_largo_sd': P['esc'][1].tolist()}
    for n_, idx in (('entrenamiento', P['tr']), ('desarrollo (2023-12-12..2024-01-13)', P['va']), ('prueba (solo conteo)', P['te'])):
        m = np.isin(dd, idx); c = int((cand & m).sum()); e = int((P['eleg'] & m).sum())
        man['tramos'][n_] = {'dias': int(len(idx)), 'filas_etiquetadas': c, 'filas_elegibles_poblacion_unica': e, 'filas_perdidas': c - e, 'perdidas_solo_cobertura_5h': c - int((cand & (P['cob5'] >= COB_MIN) & m).sum())}
    man['dias_sin_ninguna_fila_elegible'] = [P['nom'][i] for i in range(len(P['nom'])) if (cand & (dd == i)).any() and not (P['eleg'] & (dd == i)).any()]
    json.dump(man, open(f'{OUT}/manifiesto.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(man, indent=1, ensure_ascii=False)); sys.exit(0)


def delta_ic(pa, pb, y, dias, B=2000, sem=20261029):
    """Bootstrap pareado por dias; devuelve (lo, hi, replicas_descartadas por no tener las dos clases)."""
    rng = np.random.default_rng(sem); ud = np.unique(dias); porDia = {d: np.flatnonzero(dias == d) for d in ud}; ds = []; desc = 0
    for _ in range(B):
        ix = np.concatenate([porDia[d] for d in rng.choice(ud, len(ud), replace=True)])
        if len(np.unique(y[ix])) < 2: desc += 1; continue
        ds.append(roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), desc


if sys.argv[1] == 'resumen':
    yv = np.load(f'{OUT}/y_puntuacion.npy'); dias = np.load(f'{OUT}/dias_puntuacion.npy'); res = {'filas_puntuacion': int(len(yv)), 'dias_puntuacion': int(len(np.unique(dias))), 'bloque_min': BLQ, 'auc': {}, 'delta': {}}
    ruta = lambda m, v: f'{OUT}/{m}_{v}_s{SEM}{SUF}/prob_puntuacion.npy'; pv = {}
    for m, v in (('LSTM', 'sin'), ('LSTM', 'con'), ('LSTM', 'rezag'), ('GRU', 'sin'), ('GRU', 'con')):
        if os.path.exists(ruta(m, v)): pv[f'{m}/{v}'] = np.load(ruta(m, v))
    for k in ('A', 'B'):
        if os.path.exists(f'{OUT}/ET_{k}_prob_puntuacion.npy'): pv[f'ET/{k}'] = np.load(f'{OUT}/ET_{k}_prob_puntuacion.npy')
    res['auc'] = {k: roc_auc_score(yv, v) for k, v in pv.items()}
    for a, b in (('LSTM/con', 'LSTM/sin'), ('GRU/con', 'GRU/sin'), ('LSTM/con', 'LSTM/rezag'), ('ET/B', 'ET/A')):
        if a in pv and b in pv:
            d = res['auc'][a] - res['auc'][b]; lo, hi, desc = delta_ic(pv[a], pv[b], yv, dias)
            res['delta'][f'{a} - {b}'] = {'delta_auc': d, 'ic95_por_dias': [lo, hi], 'replicas_descartadas': desc, 'delta_mayor_0.002': bool(d > 0.002), 'ic_inferior_mayor_0': bool(lo > 0)}
    dl = res['delta']; g = lambda k: dl.get(k)
    if g('LSTM/con - LSTM/sin') and g('GRU/con - GRU/sin'):
        res['regla'] = {'priorizacion_LSTM_y_GRU_delta_mayor_0.002': bool(g('LSTM/con - LSTM/sin')['delta_mayor_0.002'] and g('GRU/con - GRU/sin')['delta_mayor_0.002']),
                        'senal_consistente_ic_inferior_mayor_0_LSTM_GRU_y_con_menos_rezag_LSTM': bool(g('LSTM/con - LSTM/sin')['ic_inferior_mayor_0'] and g('GRU/con - GRU/sin')['ic_inferior_mayor_0'] and bool(g('LSTM/con - LSTM/rezag') and g('LSTM/con - LSTM/rezag')['ic_inferior_mayor_0']))}
    json.dump(res, open(f'{OUT}/RESUMEN{SUF}.json', 'w', encoding='utf-8'), indent=1); print(json.dumps(res, indent=1)); sys.exit(0)

# ------------------------------------------------------------------------------------------------ comun a humo / entrenar / et
modo = sys.argv[1]; assert modo in ('humo', 'entrenar', 'et')
if modo == 'et': modelo, variante, hilos = None, None, (int(sys.argv[2]) if len(sys.argv) > 2 else 4)
else: modelo, variante = sys.argv[2], sys.argv[3]; hilos = int(sys.argv[4]) if len(sys.argv) > 4 else 4; assert modelo in ('LSTM', 'GRU') and variante in ('sin', 'con', 'rezag')
hilos = min(hilos, 4); torch.set_num_threads(hilos)
MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); Pm = {**TM.DEFECTO, **cfg['parametros']}; L = int(Pm['lote']); nv = int(Pm['ventanas'])
P = preparar(); X, S, dd, t, tau, esc = P['X'], P['S'], P['dd'], P['t'], P['tau'], P['esc']; Tb = (P['Sd'], P['Cd'], P['Nd'], P['m0'])
f_tr, f_par, f_pun, d_par, d_pun, _, _ = filas_por_tramo(P)
for nombre, arr in (('filas_entrenamiento', f_tr), ('filas_parada', f_par), ('filas_puntuacion', f_pun)):                     # el listado debe ser el congelado en el manifiesto
    if os.path.exists(f'{OUT}/{nombre}.npy'): assert (np.load(f'{OUT}/{nombre}.npy') == arr).all(), f'{nombre} distinto del listado congelado'
log('filas: entrenamiento', len(f_tr), '| parada', len(f_par), '| puntuacion', len(f_pun), '| bloque', BLQ, 'min')
rng0 = np.random.default_rng(int(Pm['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)   # escalador fino (tras construir las tablas crudas)
Yt = torch.from_numpy(S['Y']); n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
fino_extra = np.zeros((1, 1, 2), np.float32); fino_extra[..., 1] = 1.0                                                         # indicador fino 0, cobertura 1


def entrada(fin, variante):
    fin = np.asarray(fin); x = TM.ventanas(X, fin, T); B = x.shape[0]
    fino = torch.cat([x, torch.from_numpy(np.broadcast_to(fino_extra, (B, T, 2)).copy())], 2)
    larga = torch.from_numpy(larga_escalada(Tb, esc, tau[fin], LAG_MIN if variante == 'rezag' else 0, BLQ, sin=(variante == 'sin')))
    return torch.cat([larga, fino], 1)


def prob(red, variante, filas, lote=512):
    red.eval(); out = []
    with torch.inference_mode():
        for a in range(0, len(filas), lote): out.append(red(entrada(filas[a:a + lote], variante)))
    return torch.cat(out)


def hacer_red(modelo): return CP.LSTMUltimoPaso(n_rasgos=NC) if modelo == 'LSTM' else CP.GRUOficial(n_rasgos=NC)


def entrenar(modelo, variante, sem, humo):
    d = f"{OUT_HUMO if humo else OUT}/{modelo}_{variante}_s{sem}{SUF}"; os.makedirs(d, exist_ok=True)
    if not humo and os.path.exists(d + '/FIN.json'): log('ya terminado', d); return json.load(open(d + '/FIN.json'))
    npars = {v: CP.parametros(hacer_red(modelo)) for v in ('sin', 'con', 'rezag')}; assert len(set(npars.values())) == 1, npars
    torch.manual_seed(sem); red = hacer_red(modelo); npar = CP.parametros(red); print(f'PARAMETROS {modelo}: sin/con/rezag = {npars} (iguales) | pasos {NT + T}', flush=True)
    opt = torch.optim.AdamW(red.parameters(), lr=T2.LR, weight_decay=T2.WD); rng = np.random.default_rng(sem + 11); yp = Yt[torch.from_numpy(f_par)]
    tope = 2 if humo else TOPE; mejor, est, ep_m, ref, sin, hist = 1e9, None, None, 1e9, 0, []; t0 = time.time(); motivo = 'tope'
    for ep in range(tope):
        te_ = time.time(); red.train(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
        for j in range(0, nv, L):
            qb = q[j:j + L]; opt.zero_grad(); z = red(entrada(qb, variante)); y = Yt[torch.from_numpy(qb)]
            lo = (-(wp * y * F.logsigmoid(z) + wn * (1 - y) * F.logsigmoid(-z))).mean(); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); Ls += float(lo.detach()) * len(qb); nb += len(qb)
        s_tr = time.time() - te_; h = {'ep': ep + 1, 'loss_tr': Ls / nb, 'segundos_entrenamiento': round(s_tr, 1)}
        if humo: log(f"[humo {modelo}/{variante}] ep {ep+1} loss_tr {Ls/nb:.5f} | {s_tr:.1f}s (sin metricas de puntuacion)")
        else:
            lv = float(F.binary_cross_entropy_with_logits(prob(red, variante, f_par), yp)); h.update(bce_parada=lv, segundos_epoca=round(time.time() - te_, 1))
            if lv < mejor: mejor, est, ep_m = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
            if lv < ref - MEJORA_MAT: ref, sin = lv, 0
            else: sin += 1
            log(f"[{modelo}/{variante}] ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_parada {lv:.5f} | mejor {ep_m} | sin mejora {sin} | {time.time()-te_:.0f}s")
        hist.append(h)
        if not humo and ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
    res = {'modelo': modelo, 'variante': variante, 'semilla': sem, 'humo': humo, 'bloque_min': BLQ, 'pasos': NT + T, 'parametros': npar, 'epocas': len(hist), 'parada': motivo, 'segundos': round(time.time() - t0),
           'filas_entrenamiento': int(len(f_tr)), 'filas_parada': int(len(f_par)), 'filas_puntuacion': int(len(f_pun)), 'historial': hist}
    if humo: torch.save(red.state_dict(), d + '/pesos_humo.pt')
    else:
        torch.save(est, d + '/pesos.pt'); red.load_state_dict(est); np.save(d + '/prob_puntuacion.npy', torch.sigmoid(prob(red, variante, f_pun)).numpy()); res.update(mejor_epoca=ep_m, bce_parada=mejor)
    json.dump(res, open(d + '/FIN.json', 'w', encoding='utf-8'), indent=1); log(f"FIN {modelo}/{variante} | {res['segundos']} s"); return res


def resumen_5h(filas, trozo=4000):
    """30 resumenes causales de las 5 h (tau-300 .. tau-1): por rasgo, media de las 5 h (ponderada por segundos), media de la ultima hora y desviacion de las medias por minuto; escalados con el escalador largo."""
    Sd, Cd, Nd, m0 = Tb; mu_, sd_ = esc; out = []
    for a in range(0, len(filas), trozo):
        k = tau[filas[a:a + trozo]][:, None] + np.arange(-NTOK, 0)[None, :] - m0; s = Sd[k]; c = Cd[k]
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore'); m5 = s.sum(1) / c.sum(1); m1 = s[:, -60:].sum(1) / c[:, -60:].sum(1); mm = np.where(c > 0, s / np.maximum(c, 1), np.nan); dv = np.nanstd(mm, 1)
        z = lambda m: np.nan_to_num(np.clip((m - mu_) / sd_, -TM.CLIP_Z, TM.CLIP_Z), nan=0.0); out.append(np.hstack([z(m5), z(m1), np.nan_to_num(np.clip(dv / sd_, 0, TM.CLIP_Z), nan=0.0)]).astype(np.float32))
    return np.vstack(out)


def et_pareado(hilos):
    """Referente sin red: A = 40 resumenes de la ventana fina; B = A + 30 resumenes de las 5 h. MISMAS filas de entrenamiento y de puntuacion; hiperparametros y tamano de muestra de paso8_et_semillas.py."""
    from sklearn.ensemble import ExtraTreesClassifier
    fe = np.sort(np.random.default_rng(SEM).choice(f_tr, min(int(Pm['n_rival_et']), len(f_tr)), replace=False)); ye = S['Y'][fe].astype(int)
    Ae = TM.resumen_ventanas(X, fe, T); Ap = TM.resumen_ventanas(X, f_pun, T); Be = np.hstack([Ae, resumen_5h(fe)]); Bp = np.hstack([Ap, resumen_5h(f_pun)]); log('ET: A', Ae.shape, 'B', Be.shape)
    res = {'filas_entrenamiento_et': int(len(fe)), 'filas_puntuacion': int(len(f_pun)), 'semilla_modelo': SEM, 'rasgos_A': int(Ae.shape[1]), 'rasgos_B': int(Be.shape[1])}
    for k, (Er, Ep) in (('A', (Ae, Ap)), ('B', (Be, Bp))):
        et = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=50, max_features='sqrt', n_jobs=hilos, random_state=SEM).fit(Er, ye); p = et.predict_proba(Ep)[:, 1]
        np.save(f'{OUT}/ET_{k}_prob_puntuacion.npy', p); res[f'auc_{k}'] = float(roc_auc_score(S['Y'][f_pun], p)); log('ET', k, 'listo')
    json.dump(res, open(f'{OUT}/ET_RESULTADO.json', 'w', encoding='utf-8'), indent=1); return res


if modo == 'et': et_pareado(hilos)
else: entrenar(modelo, variante, SEM, modo == 'humo')
