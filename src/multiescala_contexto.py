"""PILOTO MULTIESCALA (solo validacion; NO abre la prueba): ¿aporta informacion el contexto de 1 h, 6 h y 24 h de los mismos 10 rasgos?
Contexto = media causal de cada uno de los 10 rasgos en 3 horizontes (1 h, 6 h, 24 h) = 30 rasgos, calculada en la marca de minuto tau = floor((t - 32 s)/60 s)*60 s con las filas de [tau - H, tau):
solo filas estrictamente anteriores a la ventana de 32 s. Cobertura minima 50 % de los segundos del horizonte; las filas sin cobertura (tambien para el contexto rezagado 24 h) se excluyen en TODAS las variantes.
Variantes (misma entrada de 40 canales para todas, mismo recuento de parametros): sin = 30 canales de contexto a cero; con = contexto real; rezag = contexto de 24 h antes (control de huella del dia).
Modos:  preparar            -> elegibilidad, auditoria de causalidad, manifiesto (no entrena)
        atencion [hilos] [variantes] -> RED CON ATENCION (A) con 40 canales: variantes sin / con / rezag (por defecto: sin con), semilla 20261022, validacion, punto de control por epoca.
        control [hilos] [variantes] -> Sp (control sin atencion) con 40 canales, sin / con; al final el contraste (A_con-A_sin)-(Sp_con-Sp_sin) con IC pareado por dias.
        piloto [hilos]      -> (secundario) LSTM y GRU: sin / con (y LSTM rezag), semilla 20261022, validacion; al final Delta AUC con IC pareado por dias.
Preregistro: PREREG_MULTIESCALA_PILOTO.md"""
import sys, os, json, time, glob
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch, torch.nn.functional as F
import comparadores as CP, tia1s_modelo as TM, tialif_2h as T2, brazos as BZ, h1min_tia as HT
from sklearn.metrics import roc_auc_score

T = 32; OUT = 'C:/tscmp/out/multiescala'; os.makedirs(OUT, exist_ok=True); SEM = 20261022
HORIZ = [3_600_000, 6 * 3_600_000, 24 * 3_600_000]; NOMH = ['1h', '6h', '24h']; COB_MIN = 0.5; LAG = 86_400_000; NC = 30
CORTE_ENTR, VAL_DESDE, VAL_HASTA, TEST_DESDE = '2023-12-10', '2023-12-12', '2024-01-13', '2024-01-15'
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)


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


def tabla_contexto(t, Xraw, taus):
    """Media de cada rasgo en [tau - H, tau) para cada marca tau y horizonte H; cobertura = segundos observados / segundos del horizonte."""
    out = np.full((len(taus), NC), np.nan, np.float32); cob = np.zeros((len(taus), 3), np.float32)
    e = np.searchsorted(t, taus, 'left')
    for k, h in enumerate(HORIZ):
        s = np.searchsorted(t, taus - h, 'left'); cob[:, k] = (e - s) / (h / 1000.0)
    for j in range(Xraw.shape[1]):
        v = Xraw[:, j].astype(np.float64); fin = np.isfinite(v)           # como el escalado original: los no finitos se ignoran en la media
        c = np.concatenate([[0.0], np.cumsum(np.where(fin, v, 0.0))]); cn = np.concatenate([[0], np.cumsum(fin)])
        for k, h in enumerate(HORIZ):
            s = np.searchsorted(t, taus - h, 'left'); n = cn[e] - cn[s]
            out[:, j * 3 + k] = np.where(n > 0, (c[e] - c[s]) / np.maximum(n, 1), np.nan)
    return out, cob


def preparar():
    X, S, nom, cand, dd, tr, va, te = cargar_todo(); t = S['t']; nf = int((~np.isfinite(X)).sum()); log('valores no finitos en X:', nf, '(se ignoran en las medias, como en el escalado original)')
    tau_row = ((t - 32_000) // 60_000) * 60_000
    assert (t - tau_row >= 32_000).all() and (t - tau_row < 92_000).all(), 'tau no es anterior a la ventana'
    tu, inv = np.unique(tau_row, return_inverse=True); inv = inv.reshape(-1)
    tau_all = np.union1d(tu, tu - LAG); pos_real = np.searchsorted(tau_all, tu); pos_lag = np.searchsorted(tau_all, tu - LAG)
    C, cob = tabla_contexto(t, X, tau_all); valido_tau = (cob >= COB_MIN).all(1)
    idx_real = pos_real[inv].astype(np.int32); idx_lag = pos_lag[inv].astype(np.int32); del inv
    eleg = cand & valido_tau[idx_real] & valido_tau[idx_lag]
    return X, S, nom, cand, dd, tr, va, te, t, tau_all, C, cob, valido_tau, idx_real, idx_lag, eleg


def auditar(t, X, tau_all, C, n=6):
    """Verifica que truncar las filas en tau deja intacta la entrada: recalcula el contexto con SOLO las filas anteriores a tau."""
    rng = np.random.default_rng(7); ok = True; peor = 0.0
    for i in rng.choice(np.flatnonzero(~np.isnan(C).any(1)), n, replace=False):
        e = np.searchsorted(t, tau_all[i], 'left'); c2, _ = tabla_contexto(t[:e], X[:e], tau_all[i:i + 1])
        d = float(np.nanmax(np.abs(c2[0] - C[i]))); peor = max(peor, d); ok &= d < 1e-5
    return ok, peor


if sys.argv[1] == 'preparar':
    X, S, nom, cand, dd, tr, va, te, t, tau_all, C, cob, valido_tau, idx_real, idx_lag, eleg = preparar()
    ok, peor = auditar(t, X, tau_all, C)
    man = {'filas_total': int(len(t)), 'marcas_minuto': int(len(tau_all)), 'auditoria_truncado_ok': bool(ok), 'auditoria_dif_max': peor, 'tramos': {}}
    for n_, idx in (('entrenamiento', tr), ('validacion', va), ('prueba (solo conteo)', te)):
        m = np.isin(dd, idx); man['tramos'][n_] = {'dias': int(len(idx)), 'filas_etiquetadas': int((cand & m).sum()), 'filas_elegibles': int((eleg & m).sum()), 'perdidas': int((cand & m).sum() - (eleg & m).sum())}
    por_dia = {nom[i]: [int((cand & (dd == i)).sum()), int((eleg & (dd == i)).sum())] for i in range(len(nom))}
    man['dias_sin_ninguna_fila_elegible'] = [d for d, (a, b) in por_dia.items() if a > 0 and b == 0]
    json.dump(man, open(f'{OUT}/manifiesto_contexto.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(man, indent=1, ensure_ascii=False)); sys.exit(0)

# ----------------------------------------------------------------------------------------------------------------- piloto
hilos = int(sys.argv[2]) if len(sys.argv) > 2 else 4; torch.set_num_threads(hilos)
MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}; L = int(P['lote']); nv = int(P['ventanas'])
X, S, nom, cand, dd, tr, va, te, t, tau_all, C, cob, valido_tau, idx_real, idx_lag, eleg = preparar()
f_tr, f_va = (np.flatnonzero(eleg & np.isin(dd, x)) for x in (tr, va)); log('filas elegibles: entrenamiento', len(f_tr), '| validacion', len(f_va))
rng0 = np.random.default_rng(int(P['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False)); np.save(f'{OUT}/filas_validacion.npy', fv); np.save(f'{OUT}/dias_validacion.npy', dd[fv])
pos_tr = np.unique(idx_real[f_tr]); mc, sc = np.nanmean(C[pos_tr], 0), np.nanstd(C[pos_tr], 0) + 1e-6          # escalado del contexto SOLO con entrenamiento
Cesc = np.nan_to_num(np.clip((C - mc) / sc, -TM.CLIP_Z, TM.CLIP_Z)).astype(np.float32); del C
Yt = torch.from_numpy(S['Y'])
n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)


def entrada(fin, variante):
    x = TM.ventanas(X, fin, T); B = x.shape[0]
    c = torch.zeros(B, NC) if variante == 'sin' else torch.from_numpy(Cesc[(idx_real if variante == 'con' else idx_lag)[np.asarray(fin)]])
    return torch.cat([x, c[:, None, :].expand(B, T, NC)], 2)


def validar(red, variante):
    red.eval(); out = []
    with torch.inference_mode():
        for a in range(0, len(fv), 1024): out.append(red(entrada(fv[a:a + 1024], variante)))
    lg = torch.cat(out); return float(F.binary_cross_entropy_with_logits(lg, Yt[torch.from_numpy(fv)])), torch.sigmoid(lg).numpy()


def entrenar(modelo, variante, sem):
    d = f'{OUT}/{modelo}_{variante}_s{sem}'; os.makedirs(d, exist_ok=True)
    if os.path.exists(d + '/FIN.json'): log('ya terminado', d); return json.load(open(d + '/FIN.json'))
    torch.manual_seed(sem); red = (CP.LSTMUltimoPaso(n_rasgos=10 + NC) if modelo == 'LSTM' else CP.GRUOficial(n_rasgos=10 + NC)); npar = CP.parametros(red)
    opt = torch.optim.AdamW(red.parameters(), lr=T2.LR, weight_decay=T2.WD); rng = np.random.default_rng(sem + 11)
    log(f'{modelo}/{variante}: {npar:,} parametros'); mejor, est, ep_m, ref, sin, hist, pv_m = 1e9, None, None, 1e9, 0, [], None; t0 = time.time(); motivo = 'tope'
    for ep in range(TOPE):
        red.train(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
        for j in range(0, nv, L):
            qb = q[j:j + L]; opt.zero_grad(); z = red(entrada(qb, variante)); y = Yt[torch.from_numpy(qb)]
            lo = (-(wp * y * F.logsigmoid(z) + wn * (1 - y) * F.logsigmoid(-z))).mean(); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); Ls += float(lo.detach()) * len(qb); nb += len(qb)
        lv, pv = validar(red, variante); av = TM.auc(S['Y'][fv], pv); hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av})
        if lv < mejor: mejor, est, ep_m, pv_m = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1, pv.copy()
        if lv < ref - MEJORA_MAT: ref, sin = lv, 0
        else: sin += 1
        log(f"[{modelo}/{variante}] ep {ep+1:2d} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_m} | sin mejora {sin}")
        if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
    torch.save(est, d + '/pesos.pt'); np.save(d + '/prob_validacion.npy', pv_m)
    res = {'modelo': modelo, 'variante': variante, 'semilla': sem, 'parametros': npar, 'epocas': len(hist), 'mejor_epoca': ep_m, 'bce_val': mejor, 'auc_val': hist[ep_m - 1]['auc_val'], 'parada': motivo, 'segundos': round(time.time() - t0), 'historial': hist}
    json.dump(res, open(d + '/FIN.json', 'w', encoding='utf-8'), indent=1); log(f"FIN {modelo}/{variante}: auc_val {res['auc_val']:.4f} | {res['segundos']} s"); return res


def delta_ic(pa, pb, y, dias, B=2000, sem=20261029):  # (alias delta_ic_ mas abajo)
    rng = np.random.default_rng(sem); ud = np.unique(dias); porDia = {d: np.flatnonzero(dias == d) for d in ud}; ds = []
    for _ in range(B):
        ix = np.concatenate([porDia[d] for d in rng.choice(ud, len(ud), replace=True)])
        if len(np.unique(y[ix])) < 2: continue
        ds.append(roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]))
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))



def entrenar_A(variante, sem, brazo='A'):
    d = f'{OUT}/{brazo}_{variante}_s{sem}'; os.makedirs(d, exist_ok=True)
    if os.path.exists(d + '/FIN.json'): log('ya terminado', d); return json.load(open(d + '/FIN.json'))
    torch.manual_seed(sem); red = BZ.hacer_red(brazo, T, 10 + NC); npar = BZ.parametros(red)
    din = [p_ for n, p_ in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p_ for n, p_ in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p_) for p_ in din + sin_wd}; resto = [p_ for p_ in red.parameters() if id(p_) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR); rng = np.random.default_rng(sem + 11)
    off = np.arange(-T + 1, 1)[None, :]; Mt = torch.from_numpy(S['M']); mejor, est, ep_m, ref, sin, hist, pv_m, ep0 = 1e9, None, None, 1e9, 0, [], None, 0; motivo = 'tope'; t0 = time.time(); CK = d + '/ckpt.pt'
    if os.path.exists(CK):
        ck = torch.load(CK, map_location='cpu', weights_only=False); red.load_state_dict(ck['red']); opt.load_state_dict(ck['opt']); rng.bit_generator.state = ck['rng']
        mejor, est, ep_m, ref, sin, hist, pv_m, ep0 = ck['mejor'], ck['est'], ck['ep_m'], ck['ref'], ck['sin'], ck['hist'], ck['pv_m'], ck['ep']; log('REANUDA desde la epoca', ep0)
    log(f'{brazo}/{variante}: {npar:,} parametros (40 canales)')
    for ep in range(ep0, TOPE):
        red.train(); te_ = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
        for j in range(0, nv, L):
            qb = q[j:j + L]; w_ = qb[:, None] + off; opt.zero_grad()
            lo = HT.perdida_mascara(red, entrada(qb, variante), Yt[w_], Mt[w_], wn, wp, True); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); red.attn.proyectar(); Ls += float(lo.detach()) * len(qb); nb += len(qb)
        lv, pv = validar(red, variante); av = TM.auc(S['Y'][fv], pv); hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - te_, 1)})
        if lv < mejor: mejor, est, ep_m, pv_m = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1, pv.copy()
        if lv < ref - MEJORA_MAT: ref, sin = lv, 0
        else: sin += 1
        torch.save({'red': red.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'mejor': mejor, 'est': est, 'ep_m': ep_m, 'ref': ref, 'sin': sin, 'hist': hist, 'pv_m': pv_m, 'ep': ep + 1}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
        log(f"[{brazo}/{variante}] ep {ep+1:2d} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_m} | sin mejora {sin} | {time.time()-te_:.0f}s")
        if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
    torch.save(est, d + '/pesos.pt'); np.save(d + '/prob_validacion.npy', pv_m)
    res = {'modelo': brazo, 'variante': variante, 'semilla': sem, 'parametros': npar, 'epocas': len(hist), 'mejor_epoca': ep_m, 'bce_val': mejor, 'auc_val': hist[ep_m - 1]['auc_val'], 'parada': motivo, 'segundos': round(time.time() - t0), 'historial': hist}
    json.dump(res, open(d + '/FIN.json', 'w', encoding='utf-8'), indent=1); log(f"FIN {brazo}/{variante}: auc_val {res['auc_val']:.4f} | {res['segundos']} s"); return res


if sys.argv[1] == 'atencion':
    variantes = sys.argv[3:] if len(sys.argv) > 3 else ['sin', 'con']; out_ = {}
    for v_ in variantes: out_[v_] = entrenar_A(v_, SEM)
    if 'sin' in out_ and 'con' in out_:
        y = S['Y'][fv]; dias = dd[fv]; a = np.load(f'{OUT}/A_con_s{SEM}/prob_validacion.npy'); b = np.load(f'{OUT}/A_sin_s{SEM}/prob_validacion.npy')
        d_ = roc_auc_score(y, a) - roc_auc_score(y, b); lo_, hi_ = delta_ic(a, b, y, dias)
        r_ = {'A_con': out_['con']['auc_val'], 'A_sin': out_['sin']['auc_val'], 'delta_auc_con_menos_sin': d_, 'ic95_por_dias': [lo_, hi_], 'parametros': out_['con']['parametros']}
        json.dump(r_, open(f'{OUT}/RESUMEN_A.json', 'w', encoding='utf-8'), indent=1); print(json.dumps(r_, indent=1))
    sys.exit(0)

delta_ic_ = delta_ic

def did_ic(pv, y, dias, B=2000, sem=20261029):
    """Diferencia de diferencias: (A_con - A_sin) - (Sp_con - Sp_sin), bootstrap pareado por dias (mismas filas de validacion)."""
    rng = np.random.default_rng(sem); ud = np.unique(dias); porDia = {d_: np.flatnonzero(dias == d_) for d_ in ud}; f = lambda ix, k: roc_auc_score(y[ix], pv[k][ix]); r = []
    for _ in range(B):
        ix = np.concatenate([porDia[d_] for d_ in rng.choice(ud, len(ud), replace=True)])
        if len(np.unique(y[ix])) < 2: continue
        r.append(((f(ix, 'A_con') - f(ix, 'A_sin')) - (f(ix, 'Sp_con') - f(ix, 'Sp_sin')), f(ix, 'A_con') - f(ix, 'A_sin'), f(ix, 'Sp_con') - f(ix, 'Sp_sin')))
    r = np.array(r); return {k: [float(np.percentile(r[:, i], 2.5)), float(np.percentile(r[:, i], 97.5))] for i, k in enumerate(('did', 'delta_A', 'delta_Sp'))}


if sys.argv[1] == 'control':
    out_ = {v_: entrenar_A(v_, SEM, brazo='Sp') for v_ in (sys.argv[3:] if len(sys.argv) > 3 else ['sin', 'con'])}
    falta = [k for k in ('A_con', 'A_sin', 'Sp_con', 'Sp_sin') if not os.path.exists(f'{OUT}/{k}_s{SEM}/prob_validacion.npy')]
    if falta: sys.exit(f'faltan corridas para el contraste: {falta}')
    y = S['Y'][fv]; dias = dd[fv]; pv = {k: np.load(f'{OUT}/{k}_s{SEM}/prob_validacion.npy') for k in ('A_con', 'A_sin', 'Sp_con', 'Sp_sin')}
    au = {k: roc_auc_score(y, v_) for k, v_ in pv.items()}; dA = au['A_con'] - au['A_sin']; dS = au['Sp_con'] - au['Sp_sin']
    r_ = {'auc_val': au, 'delta_A_con_menos_sin': dA, 'delta_Sp_con_menos_sin': dS, 'diferencia_de_diferencias': dA - dS, 'ic95_por_dias': did_ic(pv, y, dias)}
    json.dump(r_, open(f'{OUT}/RESUMEN_COMPARATIVO.json', 'w', encoding='utf-8'), indent=1); print(json.dumps(r_, indent=1)); sys.exit(0)


res = {}
for modelo, variante in (('LSTM', 'sin'), ('LSTM', 'con'), ('GRU', 'sin'), ('GRU', 'con'), ('LSTM', 'rezag')):
    res[(modelo, variante)] = entrenar(modelo, variante, SEM)
y = S['Y'][fv]; dias = dd[fv]; resumen = {'filas_val': int(len(fv)), 'dias_val': int(len(np.unique(dias))), 'auc': {}, 'delta': {}}
pv = {k: np.load(f'{OUT}/{k[0]}_{k[1]}_s{SEM}/prob_validacion.npy') for k in res}
for k, r in res.items(): resumen['auc'][f'{k[0]}/{k[1]}'] = {'parametros': r['parametros'], 'auc_val': r['auc_val'], 'epocas': r['epocas']}
for a, b in ((('LSTM', 'con'), ('LSTM', 'sin')), (('GRU', 'con'), ('GRU', 'sin')), (('LSTM', 'con'), ('LSTM', 'rezag')), (('LSTM', 'rezag'), ('LSTM', 'sin'))):
    d = roc_auc_score(y, pv[a]) - roc_auc_score(y, pv[b]); lo, hi = delta_ic(pv[a], pv[b], y, dias)
    resumen['delta'][f'{a[0]}/{a[1]} - {b[0]}/{b[1]}'] = {'delta_auc': d, 'ic95_por_dias': [lo, hi]}
json.dump(resumen, open(f'{OUT}/RESUMEN_PILOTO.json', 'w', encoding='utf-8'), indent=1); print(json.dumps(resumen, indent=1))
