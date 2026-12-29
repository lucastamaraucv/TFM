"""RED HIBRIDA A (TS-LIF con atencion) con VENTANA LARGA DE 5 HORAS. Reglas selladas: C:/tscmp/out/DISENO_HIBRIDO_VENTANA_LARGA_5H.md (v2) y PREREG_HIBRIDO_VENTANA_LARGA_5H_REGLAS_SHA256.txt
Entrada de A = K tokens largos + 32 s finos, T = K + 32, 12 canales (10 rasgos + indicador largo(1)/fino(0) + cobertura). Bloques de 300/K minutos: K=300 (1 min), K=60 (5 min), K=20 (15 min);
medias ponderadas por segundos observados en [tau - 5 h, tau), tau = inicio de la ventana fina (T - 31 s) truncado al minuto. Huecos = cobertura 0. Escalador largo con los minutos unicos del tramo de entrenamiento.
Perdida: la misma de A (h1min_tia.perdida_mascara) con mascara 0 en las K posiciones largas (quedan FUERA del denominador); las 32 finas conservan etiquetas y pesos relativos. Se puntua el logit del ultimo segundo.
Variantes: con = valores largos reales | sin = SOLO los 10 valores largos a cero (indicador y cobertura reales) | rezag = valores de exactamente 24 h de reloj antes. Parametros identicos para un mismo K.
Perdida: perdida_hibrida = HT.perdida_mascara con l_cur y la dispersion de p calculadas SOLO sobre las 32 posiciones finas (identica a HT.perdida_mascara si T = 32).
Modos: sello <K> | auditar | humo <K> [hilos] (2 epocas, sin metricas de puntuacion, pesos descartados) | entrenar <K> <sin|con|rezag> [hilos] (NO lanzar sin sellar la resolucion) | resumen <K>
La poblacion y los listados de filas son los de la preparacion de la ventana de 5 h (C:/tscmp/out/ventana5h/*.npy, con su SHA-256 en manifiesto.json)."""
import sys, os, json, time, glob, hashlib
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch, torch.nn.functional as F
import tia1s_modelo as TM, tialif_2h as T2, brazos as BZ, h1min_tia as HT
from sklearn.metrics import roc_auc_score

T = 32; NTOK = 300; LAG_MIN = 1440; COB_MIN = 0.5; NC = 12; SEM = 20261022; SEM_PUNT = 20261202; N_PARADA = 8192; N_PUNT_MAX = 100_000
OUT_LISTAS = 'C:/tscmp/out/ventana5h'; OUT = 'C:/tscmp/out/hibrido5h'; OUT_HUMO = 'C:/tscmp/out/hibrido5h_humo'
CORTE_ENTR, VAL_DESDE, VAL_HASTA, TEST_DESDE = '2023-12-10', '2023-12-12', '2024-01-13', '2024-01-15'
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
modo = sys.argv[1]; assert modo in ('auditar', 'humo', 'entrenar', 'resumen', 'sello')
K = int(sys.argv[2]) if modo != 'auditar' else 60; assert K in (20, 60, 300); BLQ = NTOK // K; TT = K + T; SUF = f'_K{K}'
os.makedirs(OUT, exist_ok=True); os.makedirs(OUT_HUMO, exist_ok=True)


# ------------------------------------------------------------------------------------------------ datos (misma preparacion que ventana_larga_5h.py)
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
    m = t // 60_000; mins, ini, n = np.unique(m, return_index=True, return_counts=True)
    Sd = np.zeros((tam, 10), np.float64); Cd = np.zeros((tam, 10), np.int32); Nd = np.zeros(tam, np.int32)
    for j in range(10):
        v = X[:, j].astype(np.float64); fin = np.isfinite(v)
        Sd[mins - m0, j] = np.add.reduceat(np.where(fin, v, 0.0), ini); Cd[mins - m0, j] = np.add.reduceat(fin.astype(np.int64), ini)
    Nd[mins - m0] = n; return Sd, Cd, Nd, mins, ini


def larga_escalada(Tb, esc, tau_arr, lag=0, blq=BLQ, sin=False):
    """[B, 300/blq, 12]: bloques de blq minutos en [tau-lag-300, tau-lag), media ponderada por segundos observados, escalada con el escalador congelado."""
    Sd, Cd, Nd, m0 = Tb; mu, sd = esc; nt = NTOK // blq; tau_arr = np.asarray(tau_arr, np.int64)
    k = (tau_arr - lag - NTOK - m0)[:, None, None] + (np.arange(nt) * blq)[None, :, None] + np.arange(blq)[None, None, :]
    s = Sd[k].sum(2); c = Cd[k].sum(2); n = Nd[k].sum(2)
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan); z = np.nan_to_num(np.clip((mean - mu) / sd, -TM.CLIP_Z, TM.CLIP_Z), nan=0.0)
    out = np.zeros((len(tau_arr), nt, NC), np.float32)
    if not sin: out[..., :10] = z
    out[..., 10] = 1.0; out[..., 11] = n / (60.0 * blq); return out


def escalador_largo(Sd, Cd, dia_d, tr):
    mv = np.where(Cd > 0, Sd / np.maximum(Cd, 1), np.nan)[np.isin(dia_d, tr)]
    mu = np.nanmean(mv, 0); sd = np.nanstd(mv, 0); mu = np.where(np.isfinite(mu), mu, 0.0); sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0); return mu, sd


def preparar():
    X, S, nom, cand, dd, tr, va, te = cargar_todo(); t = S['t']; Fms = t - 31_000; tau = Fms // 60_000
    assert (tau * 60_000 <= Fms).all() and (Fms - tau * 60_000 < 60_000).all(), 'el final del ultimo minuto usado debe ser <= F'
    m0 = int(t[0] // 60_000) - NTOK - LAG_MIN - 120; tam = int(t[-1] // 60_000) - m0 + 3
    Sd, Cd, Nd, mins, ini = tablas(t, X, m0, tam); dia_d = np.full(tam, -1, np.int32); dia_d[mins - m0] = dd[ini]
    cs = np.concatenate([[0], np.cumsum(Nd, dtype=np.int64)]); cob = lambda desde, hasta: (cs[hasta - m0] - cs[desde - m0]) / (60.0 * NTOK)
    cob5 = cob(tau - NTOK, tau); cob5l = cob(tau - NTOK - LAG_MIN, tau - LAG_MIN); eleg = cand & (cob5 >= COB_MIN) & (cob5l >= COB_MIN)
    return dict(X=X, S=S, nom=nom, cand=cand, dd=dd, tr=tr, va=va, te=te, t=t, Fms=Fms, tau=tau, Sd=Sd, Cd=Cd, Nd=Nd, m0=m0, tam=tam, cob5=cob5, cob5l=cob5l, eleg=eleg, esc=escalador_largo(Sd, Cd, dia_d, tr))


def filas_por_tramo(P):
    dd, eleg, va, tr = P['dd'], P['eleg'], P['va'], P['tr']
    f_tr = np.flatnonzero(eleg & np.isin(dd, tr)); dias_con = [d for d in va if (eleg & (dd == d)).any()]; nh = len(dias_con) // 2; d_par, d_pun = dias_con[:nh], dias_con[nh:]
    f_par_todas = np.flatnonzero(eleg & np.isin(dd, d_par)); f_pun_todas = np.flatnonzero(eleg & np.isin(dd, d_pun))
    f_par = np.sort(np.random.default_rng(SEM).choice(f_par_todas, min(N_PARADA, len(f_par_todas)), replace=False))
    f_pun = f_pun_todas if len(f_pun_todas) <= N_PUNT_MAX else np.sort(np.random.default_rng(SEM_PUNT).choice(f_pun_todas, N_PUNT_MAX, replace=False))
    return f_tr, f_par, f_pun, d_par, d_pun


def auditar_tokens(P, n=6):
    """Causalidad malla -> tokens: truncar la malla en F (filas con t <= F), escalador congelado, recalcular los tokens (K = 300, 60, 20; reales y rezag) -> diferencia 0."""
    t, X, tau, Fms, esc = P['t'], P['X'], P['tau'], P['Fms'], P['esc']; rng = np.random.default_rng(7); res = {'marcas': n, 'dif_max_tokens': 0.0, 'dif_max_cobertura_elegibilidad': 0.0}
    for i in rng.choice(np.flatnonzero(P['eleg']), n, replace=False):
        e = int(np.searchsorted(t, Fms[i], 'right')); S2, C2, N2, _, _ = tablas(t[:e], X[:e], P['m0'], P['tam']); Tb1 = (P['Sd'], P['Cd'], P['Nd'], P['m0']); Tb2 = (S2, C2, N2, P['m0'])
        for blq in (1, 5, 15):
            for lag in (0, LAG_MIN):
                a = larga_escalada(Tb1, esc, [tau[i]], lag, blq); b = larga_escalada(Tb2, esc, [tau[i]], lag, blq); res['dif_max_tokens'] = max(res['dif_max_tokens'], float(np.abs(a - b).max()))
        for lag, ref in ((0, P['cob5'][i]), (LAG_MIN, P['cob5l'][i])):
            d_ = N2[tau[i] - lag - NTOK - P['m0']:tau[i] - lag - P['m0']].sum() / (60.0 * NTOK); res['dif_max_cobertura_elegibilidad'] = max(res['dif_max_cobertura_elegibilidad'], float(abs(d_ - ref)))
    res.update(final_ultimo_minuto_menor_igual_F_en_todas_las_filas=bool((tau * 60_000 <= Fms).all()), rezag_desplazamiento_min=LAG_MIN, K_auditados=[300, 60, 20])
    res['ok'] = bool(res['dif_max_tokens'] == 0.0 and res['dif_max_cobertura_elegibilidad'] == 0.0 and res['final_ultimo_minuto_menor_igual_F_en_todas_las_filas']); return res


def delta_ic(pa, pb, y, dias, B=2000, sem=20261029):
    rng = np.random.default_rng(sem); ud = np.unique(dias); porDia = {d: np.flatnonzero(dias == d) for d in ud}; ds = []; desc = 0
    for _ in range(B):
        ix = np.concatenate([porDia[d] for d in rng.choice(ud, len(ud), replace=True)])
        if len(np.unique(y[ix])) < 2: desc += 1; continue
        ds.append(roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), desc


if modo == 'resumen':
    yv = np.load(f'{OUT_LISTAS}/y_puntuacion.npy'); dias = np.load(f'{OUT_LISTAS}/dias_puntuacion.npy'); ruta = lambda v: f'{OUT}/A_{v}_s{SEM}{SUF}/prob_puntuacion.npy'
    pv = {v: np.load(ruta(v)) for v in ('sin', 'con', 'rezag') if os.path.exists(ruta(v))}; res = {'K': K, 'filas_puntuacion': int(len(yv)), 'dias_puntuacion': int(len(np.unique(dias))), 'auc': {f'A_{v}': roc_auc_score(yv, p) for v, p in pv.items()}, 'delta': {}}
    for a, b in (('con', 'sin'), ('con', 'rezag')):
        if a in pv and b in pv:
            d = res['auc'][f'A_{a}'] - res['auc'][f'A_{b}']; lo, hi, desc = delta_ic(pv[a], pv[b], yv, dias)
            res['delta'][f'A_{a} - A_{b}'] = {'delta_auc': d, 'ic95_por_dias': [lo, hi], 'replicas_descartadas': desc, 'delta_mayor_0.002': bool(d > 0.002), 'ic_inferior_mayor_0': bool(lo > 0)}
    if 'A_con - A_sin' in res['delta']: res['decision_primaria'] = bool(res['delta']['A_con - A_sin']['delta_mayor_0.002'] and res['delta']['A_con - A_sin']['ic_inferior_mayor_0'])
    json.dump(res, open(f'{OUT}/RESUMEN{SUF}.json', 'w', encoding='utf-8'), indent=1); print(json.dumps(res, indent=1)); sys.exit(0)

if modo == 'sello':
    sello_cfg = {'fecha_hora_local': time.strftime('%Y-%m-%d %H:%M:%S %z')}
    arch = {'DISENO_HIBRIDO_VENTANA_LARGA_5H.md': 'C:/tscmp/out/DISENO_HIBRIDO_VENTANA_LARGA_5H.md', 'hibrido_ventana_larga.py': 'C:/tscmp/src/hibrido_ventana_larga.py', 'ventana_larga_5h.py': 'C:/tscmp/src/ventana_larga_5h.py',
            'h1min_tia.py': 'C:/tscmp/codigo/cloud/h1min_tia.py', 'tialif_2h.py': 'C:/tscmp/codigo/cloud/tialif_2h.py', 'brazos.py': 'C:/tscmp/src/brazos.py', 'tia1s_modelo.py': 'C:/tscmp/codigo/cloud/tia1s_modelo.py',
            'tiafix_atencion.py': 'C:/tscmp/codigo/cloud/tiafix_atencion.py', 'filas_entrenamiento.npy': f'{OUT_LISTAS}/filas_entrenamiento.npy', 'filas_parada.npy': f'{OUT_LISTAS}/filas_parada.npy', 'filas_puntuacion.npy': f'{OUT_LISTAS}/filas_puntuacion.npy',
            'manifiesto.json (ventana5h)': f'{OUT_LISTAS}/manifiesto.json', 'auditoria_tokens.json': f'{OUT}/auditoria_tokens.json',
            'referencia_parada.py': 'C:/tscmp/src/referencia_parada.py', 'REFERENCIA_PARADA.json': f'{OUT}/REFERENCIA_PARADA.json', 'cadena_HIBRIDO5H.sh': 'C:/tscmp/cadena_HIBRIDO5H.sh',
            'prueba_perdida_hibrida.py': 'C:/tscmp/src/prueba_perdida_hibrida.py', 'prueba_perdida_hibrida_penalizaciones_activas.json': f'{OUT}/prueba_perdida_hibrida_penalizaciones_activas.json'}
    arch.update({n_ + '.npy': f'{OUT}/{n_}.npy' for n_ in ('escalador_fino_mu', 'escalador_fino_sd', 'escalador_largo_mu', 'escalador_largo_sd')})
    arch[f'HUMO_A_con_K{K}.json'] = f'{OUT_HUMO}/HUMO_A_con_K{K}.json'; arch[f'verificaciones_K{K}.json'] = f'{OUT_HUMO}/verificaciones_K{K}.json'
    sello_cfg['sha256'] = {n_: sha(f_) for n_, f_ in arch.items()}; hm = json.load(open(f'{OUT_HUMO}/HUMO_A_con_K{K}.json', encoding='utf-8')); ver = hm['verificaciones']; t2 = hm['historial'][1]['segundos_epoca_con_parada']
    cfgm = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); Pm_ = {**TM.DEFECTO, **cfgm['parametros']}
    sello_cfg['configuracion'] = {'K': K, 'T': TT, 'bloque_min': BLQ, 'parametros': ver['parametros_A_K'], 'semilla': SEM, 'semilla_sorteo_ventanas': SEM + 11, 'LR': T2.LR, 'WD': T2.WD, 'CLIP': T2.CLIP, 'minimo_epocas': 24, 'paciencia': 10, 'mejora_material_bce': 1e-4, 'tope_epocas': 80,
                                  'lote': int(Pm_['lote']), 'ventanas_por_epoca': int(Pm_['ventanas']), 'hilos': 4, 'perdida': 'perdida_hibrida (l_cur y dispersion de p solo en las 32 posiciones finas; largas con mascara 0 fuera del denominador)',
                                  'punto_de_control': 'BCE minimo en los dias de parada (8 192 filas fijas)', 'puntuacion': 'ROC-AUC en los dias de puntuacion (100 000 filas fijas, semilla 20261202)'}
    sello_cfg['regla_de_coste'] = {'t2_segunda_epoca_con_paso_de_parada_s': t2, 'umbrales_s': [300, 1080], 'resultado': ('t2 <= 300 s: medir tambien K = 300' if t2 <= 300 else ('300 < t2 <= 1080 s: K = 60' if t2 <= 1080 else 't2 > 1080 s: pasar a K = 20')), 'K_del_humo': K}
    sello_cfg['orden_de_ejecucion'] = 'en serie, 4 hilos cada una: con -> sin -> resumen(con-sin) -> rezag -> resumen completo'
    sello_cfg['regla_de_decision'] = 'A_con - A_sin > 0,002 de ROC-AUC en los dias de puntuacion y limite inferior del IC95 pareado por dias > 0 (2 000 replicas, semilla 20261029; replicas sin las dos clases descartadas y contadas); rezag aparte; la prueba permanece cerrada'
    sello_cfg['regla_seguimiento_auc_parada'] = ('En el modo entrenar se registra por epoca el ROC-AUC en las 8 192 filas de PARADA (auc_parada) en el log y en el historial de FIN.json, con segundos_seguimiento medidos aparte. Es SOLO seguimiento: la BCE de parada elige el punto de control; '
                                                 'el AUC de parada no interviene en la parada, ni en reinicios, ni en cambios de epocas, ni en la ejecucion de rezag; la decision sigue siendo con - sin en los dias de puntuacion, que siguen cerrados. La regla de coste usa el t2 del humo.')
    sello_cfg['regla_referencia_descriptiva'] = ('REFERENCIA_PARADA.json: ROC-AUC de A (y S, Sp) de 10 canales y 32 s, modelos ya entrenados del panel completo (out/todos/*_s20261022/pesos.pt, los de BASE_10_CANALES_en_filas_multiescala.json), en las mismas 8 192 filas de parada. '
                                                 'Etiqueta: referencia descriptiva, modelo ya entrenado; no entra en la decision. Se documenta que la seleccion de epoca de esos modelos uso filas de todos los dias de desarrollo.')
    sello_cfg['nota_codigo_humo'] = 'El humo definitivo se ejecuto con la version del script anterior a anadir auc_parada/segundos_seguimiento; la diferencia solo afecta al modo entrenar (el humo no calcula metricas); el SHA-256 sellado es el de la version final.'
    sello_cfg['comprobaciones'] = ver; sello_cfg['humo_definitivo'] = {k_: hm[k_] for k_ in ('K', 'T', 'parametros', 'segundos', 'historial', 'humo')}
    json.dump(sello_cfg, open(f'{OUT}/SELLO_CONFIGURACION.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(sello_cfg['sha256'], indent=1)); print('SHA256 del sello:', sha(f'{OUT}/SELLO_CONFIGURACION.json')); sys.exit(0)

# ------------------------------------------------------------------------------------------------------------- red A y entrenamiento
hilos = int(sys.argv[-1]) if len(sys.argv) > 3 and sys.argv[-1].isdigit() and modo != 'auditar' and (modo == 'humo' or len(sys.argv) > 4) else 4; hilos = min(hilos, 4); torch.set_num_threads(hilos)
MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); Pm = {**TM.DEFECTO, **cfg['parametros']}; L = int(Pm['lote']); nv = int(Pm['ventanas'])
P = preparar()
if modo == 'auditar':
    aud = auditar_tokens(P); json.dump(aud, open(f'{OUT}/auditoria_tokens.json', 'w', encoding='utf-8'), indent=1); print(json.dumps(aud, indent=1)); sys.exit(0)
X, S, dd, tau, esc = P['X'], P['S'], P['dd'], P['tau'], P['esc']; Tb = (P['Sd'], P['Cd'], P['Nd'], P['m0'])
f_tr, f_par, f_pun, d_par, d_pun = filas_por_tramo(P)
for nombre, arr in (('filas_entrenamiento', f_tr), ('filas_parada', f_par), ('filas_puntuacion', f_pun)):                       # coinciden con los listados sellados (SHA-256 en manifiesto.json)
    assert (np.load(f'{OUT_LISTAS}/{nombre}.npy') == arr).all(), f'{nombre} distinto del listado congelado'
log(f'K={K} (bloques de {BLQ} min), T={TT} | filas: entrenamiento {len(f_tr)} | parada {len(f_par)} | puntuacion {len(f_pun)} | hilos {hilos}')
rng0 = np.random.default_rng(int(Pm['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
for nm_, v_ in (('escalador_fino_mu', mu), ('escalador_fino_sd', sd), ('escalador_largo_mu', esc[0]), ('escalador_largo_sd', esc[1])): np.save(f'{OUT}/{nm_}.npy', np.asarray(v_))
Yt, Mt = torch.from_numpy(S['Y']), torch.from_numpy(S['M']); n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
fino_extra = np.zeros((1, 1, 2), np.float32); fino_extra[..., 1] = 1.0; off = np.arange(-T + 1, 1)[None, :]


def entrada(fin, variante):
    fin = np.asarray(fin); x = TM.ventanas(X, fin, T); B = x.shape[0]
    fino = torch.cat([x, torch.from_numpy(np.broadcast_to(fino_extra, (B, T, 2)).copy())], 2)
    larga = torch.from_numpy(larga_escalada(Tb, esc, tau[fin], LAG_MIN if variante == 'rezag' else 0, BLQ, sin=(variante == 'sin'))); return torch.cat([larga, fino], 1)    # [B, K+32, 12]


def etiquetas(fin):
    """Etiqueta y mascara por posicion [B, K+32]: las K largas con etiqueta 0 y MASCARA 0 (fuera del denominador); las 32 finas con sus etiquetas reales, como A con T = 32."""
    w_ = np.asarray(fin)[:, None] + off; z = torch.zeros(len(fin), K); return torch.cat([z, Yt[w_]], 1), torch.cat([z, Mt[w_]], 1)


EJE_T_CUR = [1, 1, 2, 2, 2, 2, 1, 1, 1, 1]          # eje temporal de cada tensor de cur = [c_e, s0, c_q, c_k, c_v, c_out, c_o, c1, c2, f2 + z]


def perdida_hibrida(red, xb, yb, mb, wn, wp, n_finas=T):
    """Identica a HT.perdida_mascara salvo que l_cur y la dispersion de las probabilidades (ps) se calculan SOLO sobre las ultimas n_finas posiciones. Con T = n_finas coincide con ella."""
    logit, la, _, cur, sch = red.todo(xb); Tn = logit.shape[1]; assert len(cur) == len(EJE_T_CUR)
    w = torch.ones(Tn); w[-1] = T2.LAST_W; w = (w / w.mean())[None] * mb
    ce = lambda z: ((-(wp * yb * F.logsigmoid(z) + wn * (1 - yb) * F.logsigmoid(-z))) * w).sum() / w.sum().clamp(min=1e-8)
    pf = torch.sigmoid(logit[:, Tn - n_finas:]); ps = torch.sqrt(torch.clamp((pf - pf.mean()).pow(2).mean(), min=1e-12))
    l_stab = torch.stack([v.pow(2).sum() for v in sch]).sum()
    for c, ax in zip(cur, EJE_T_CUR): assert c.shape[ax] == Tn, (tuple(c.shape), ax, Tn)
    l_cur = torch.stack([torch.relu(c.narrow(ax, Tn - n_finas, n_finas).abs() - T2.CMAX).pow(2).sum() for c, ax in zip(cur, EJE_T_CUR)]).sum()
    return ce(logit) + T2.L_ATT * ce(la) + T2.L2 * l_stab + T2.L3 * l_cur + T2.LPS * torch.relu(T2.MIN_PS - ps).pow(2)


def hacer_red_A(): return BZ.hacer_red('A', TT, NC)


def parada_bce(red, variante):
    red.eval(); out = []
    with torch.inference_mode():
        for a in range(0, len(f_par), 256): out.append(red(entrada(f_par[a:a + 256], variante)))
    lg = torch.cat(out); return float(F.binary_cross_entropy_with_logits(lg, Yt[torch.from_numpy(f_par)])), torch.sigmoid(lg).numpy()


def verificaciones(variante='con'):
    """Parametros iguales entre variantes, mascara, logit del ultimo segundo, gradiente en la entrada larga y causalidad de la atencion sobre los bloques largos."""
    r = {'K': K, 'T': TT}; r['parametros_A_K'] = {v: BZ.parametros(hacer_red_A()) for v in ('sin', 'con', 'rezag')}; assert len(set(r['parametros_A_K'].values())) == 1; r['parametros_A_10canales_T32'] = BZ.parametros(BZ.hacer_red('A', 32, 10))
    torch.manual_seed(SEM); red = hacer_red_A(); r['parametros_por_K'] = {str(k): BZ.parametros(BZ.hacer_red('A', k + T, NC)) for k in (20, 60, 300)}
    # comprobacion (a): con T = 32 (sin tokens largos; red A de 12 canales y lote real) perdida_hibrida == HT.perdida_mascara; (b) con T = K + 32 se informan ambas
    fin = f_tr[:16]; w_ = fin[:, None] + off; x32 = torch.cat([TM.ventanas(X, fin, T), torch.from_numpy(np.broadcast_to(fino_extra, (16, T, 2)).copy())], 2); red32 = BZ.hacer_red('A', T, NC); red32.eval()
    with torch.no_grad(): a1 = float(HT.perdida_mascara(red32, x32, Yt[w_], Mt[w_], wn, wp, True)); a2 = float(perdida_hibrida(red32, x32, Yt[w_], Mt[w_], wn, wp))
    r['perdida_T32'] = {'HT_perdida_mascara': a1, 'perdida_hibrida': a2, 'dif_abs': abs(a1 - a2)}; assert abs(a1 - a2) <= 1e-7, (a1, a2)
    yb, mb = etiquetas(fin); red.eval()
    with torch.no_grad(): b1 = float(HT.perdida_mascara(red, entrada(fin, 'con'), yb, mb, wn, wp, True)); b2 = float(perdida_hibrida(red, entrada(fin, 'con'), yb, mb, wn, wp))
    r[f'perdida_T{TT}'] = {'HT_perdida_mascara': b1, 'perdida_hibrida': b2, 'dif_abs': abs(b1 - b2)}
    fin = f_tr[:16]; yb, mb = etiquetas(fin); assert mb[:, :K].sum() == 0 and yb[:, :K].sum() == 0 and bool((mb[:, K:] == Mt[torch.from_numpy(fin[:, None] + off)]).all()); r['mascara_largas_cero_y_finas_iguales_a_A_T32'] = True
    red.eval(); x = entrada(fin, 'con')
    with torch.no_grad(): lg = red.todo(x)[0]; assert lg.shape == (16, TT) and torch.equal(red(x), lg[:, -1]); r['logit_puntuado_es_el_ultimo_segundo'] = True
    # gradiente respecto de la entrada larga (modo entrenamiento, perdida de A con mascara)
    red.train(); xg = entrada(fin, 'con').clone().requires_grad_(True); perdida_hibrida(red, xg, yb, mb, wn, wp).backward()
    r['gradiente_entrada_larga_suma_abs'] = float(xg.grad[:, :K, :10].abs().sum()); r['gradiente_entrada_fina_suma_abs'] = float(xg.grad[:, K:, :10].abs().sum()); assert r['gradiente_entrada_larga_suma_abs'] > 0
    r['gradiente_en_pesos_cabeza_atencion_wq_no_nulo'] = bool(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in red.named_parameters() if '.w_q.' in n))
    # causalidad: tocar la posicion p no cambia los logits anteriores; tocar un bloque largo SI cambia el ultimo logit (la atencion lo consulta)
    red.eval(); x0 = entrada(fin, 'con'); causal = True; ultimo_cambia = False
    with torch.no_grad():
        l0 = red.todo(x0)[0]
        for p in (K // 2, K + 10, TT - 1):
            x1 = x0.clone(); x1[:, p, :10] += 1.0; l1 = red.todo(x1)[0]; causal &= bool((l1[:, :p] - l0[:, :p]).abs().max() == 0)
        x1 = x0.clone(); x1[:, 0, :10] += 3.0; ultimo_cambia = bool((red.todo(x1)[0][:, -1] - l0[:, -1]).abs().max() > 0); x1 = x0.clone(); x1[:, 5, :10] += 3.0; ultimo_cambia &= bool((red.todo(x1)[0][:, -1] - l0[:, -1]).abs().max() > 0)
    r['atencion_causal_cambiar_posicion_p_no_altera_logits_anteriores'] = bool(causal); r['cambiar_bloque_largo_altera_el_logit_final'] = ultimo_cambia; assert causal; return r


def entrenar_A(variante, sem, humo):
    d = f"{OUT_HUMO if humo else OUT}/A_{variante}_s{sem}{SUF}"; os.makedirs(d, exist_ok=True); CK = d + '/ckpt.pt'
    if not humo and os.path.exists(d + '/FIN.json'): log('ya terminado', d); return json.load(open(d + '/FIN.json'))
    torch.manual_seed(sem); red = hacer_red_A(); npar = BZ.parametros(red)
    din = [p_ for n, p_ in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p_ for n, p_ in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p_) for p_ in din + sin_wd}; resto = [p_ for p_ in red.parameters() if id(p_) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR); rng = np.random.default_rng(sem + 11)
    mejor, est, ep_m, ref, sin, hist, ep0 = 1e9, None, None, 1e9, 0, [], 0; motivo = 'tope'; t0 = time.time()
    if not humo and os.path.exists(CK):
        ck = torch.load(CK, map_location='cpu', weights_only=False); red.load_state_dict(ck['red']); opt.load_state_dict(ck['opt']); rng.bit_generator.state = ck['rng']
        mejor, est, ep_m, ref, sin, hist, ep0 = ck['mejor'], ck['est'], ck['ep_m'], ck['ref'], ck['sin'], ck['hist'], ck['ep']; log('REANUDA desde la epoca', ep0)
    log(f'A/{variante}: {npar:,} parametros, T={TT}')
    for ep in range(ep0, 2 if humo else TOPE):
        red.train(); te_ = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
        for j in range(0, nv, L):
            qb = q[j:j + L]; yb, mb = etiquetas(qb); opt.zero_grad(); lo = perdida_hibrida(red, entrada(qb, variante), yb, mb, wn, wp); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); red.attn.proyectar(); Ls += float(lo.detach()) * len(qb); nb += len(qb)
        s_tr = time.time() - te_; lv, pp = parada_bce(red, variante); seg = time.time() - te_                               # t_ep = entrenamiento + paso de parada (el AUC de seguimiento NO entra en t_ep)
        hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_parada': lv, 'segundos_entrenamiento': round(s_tr, 1), 'segundos_epoca_con_parada': round(seg, 1)})
        if not humo:                                                                                                     # SOLO seguimiento: ROC-AUC en las 8 192 filas de parada; no interviene en la parada, el punto de control ni los reinicios
            ts_ = time.time(); auc_p = float(roc_auc_score(S['Y'][f_par], pp)); hist[-1]['auc_parada'] = auc_p; hist[-1]['segundos_seguimiento'] = round(time.time() - ts_, 3)
        if humo: log(f"[humo A/{variante} K={K}] ep {ep+1} loss_tr {Ls/nb:.5f} | entrenamiento {s_tr:.1f}s | epoca con parada {seg:.1f}s (sin metricas de puntuacion)"); continue
        if lv < mejor: mejor, est, ep_m = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
        if lv < ref - MEJORA_MAT: ref, sin = lv, 0
        else: sin += 1
        torch.save({'red': red.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'mejor': mejor, 'est': est, 'ep_m': ep_m, 'ref': ref, 'sin': sin, 'hist': hist, 'ep': ep + 1}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
        log(f"[A/{variante} K={K}] ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_parada {lv:.5f} auc_parada {auc_p:.4f} (solo seguimiento) | mejor {ep_m} | sin mejora {sin} | {seg:.0f}s (seguimiento {hist[-1]['segundos_seguimiento']}s)")
        if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
    res = {'modelo': 'A', 'variante': variante, 'K': K, 'bloque_min': BLQ, 'T': TT, 'semilla': sem, 'humo': humo, 'parametros': npar, 'epocas': len(hist), 'parada': motivo, 'segundos': round(time.time() - t0), 'historial': hist}
    if not humo:
        torch.save(est, d + '/pesos.pt'); red.load_state_dict(est); red.eval(); pr = []
        with torch.inference_mode():
            for a in range(0, len(f_pun), 256): pr.append(torch.sigmoid(red(entrada(f_pun[a:a + 256], variante))))
        np.save(d + '/prob_puntuacion.npy', torch.cat(pr).numpy()); res.update(mejor_epoca=ep_m, bce_parada=mejor)
    json.dump(res, open(d + '/FIN.json', 'w', encoding='utf-8'), indent=1); log(f"FIN A/{variante} K={K} | {res['segundos']} s"); return res


if modo == 'humo':
    ver = verificaciones(); print(json.dumps(ver, indent=1), flush=True); json.dump(ver, open(f'{OUT_HUMO}/verificaciones{SUF}.json', 'w', encoding='utf-8'), indent=1)
    r = entrenar_A('con', SEM, True); r['verificaciones'] = ver; json.dump(r, open(f'{OUT_HUMO}/HUMO_A_con{SUF}.json', 'w', encoding='utf-8'), indent=1)
    import shutil; shutil.rmtree(f'{OUT_HUMO}/A_con_s{SEM}{SUF}', ignore_errors=True)                                          # los pesos del humo se descartan
    log(f"t2 (segunda epoca completa con paso de parada) = {r['historial'][1]['segundos_epoca_con_parada']} s")
else:
    entrenar_A(sys.argv[3], SEM, False)
