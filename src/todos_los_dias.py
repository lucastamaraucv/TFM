"""Analisis con TODOS los dias validos (291 de 320): pares (146) + intercalados (145), en orden cronologico, con los MISMOS cortes de fecha que la comparacion historica (V2).
Tramos por fecha: entrenamiento <= 2023-12-10; embargo 2023-12-11 y 2024-01-14; validacion 2023-12-12..2024-01-13; prueba >= 2024-01-15.
Modos:  manifiesto                       -> cuenta dias y filas por tramo (no entrena, no puntua nada)
        entrenar <A|S|Sp> <semilla> [hilos]  -> entrena una red con la tuberia de V2 (reanudable), sin mirar la prueba
        evaluar [hilos] [n_semillas=5]   -> puntua la prueba (200 000 filas, semilla de muestreo 20261201) con el ensamble de las semillas; se niega si falta alguna red
Protocolo: PREREG_TODOS_LOS_DIAS.md"""
import sys, os, json, time, hashlib
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch
import tia1s_modelo as TM
T = 32; OUT = 'C:/tscmp/out/todos'; os.makedirs(OUT, exist_ok=True); SEM = 20261022; SEM_MUESTREO = 20261201; N_PRUEBA = 200_000; B_BOOT = 10_000
CORTE_ENTR, EMBARGO, VAL_DESDE, VAL_HASTA, TEST_DESDE = '2023-12-10', ('2023-12-11', '2024-01-14'), '2023-12-12', '2024-01-13', '2024-01-15'
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
def cargar_todo():
    import glob
    TM.DIR_NPZ = 'C:/datos_tslif/seg_fase0'; pares = TM._npz_lista(); Dp = TM._npz_cargar(pares)
    TM.DIR_NPZ = 'C:/datos_tslif/seg_impares'; imp = sorted(os.path.basename(f)[:10] for f in glob.glob('C:/datos_tslif/seg_impares/*.npz')); Di = TM._npz_cargar(imp)
    D = {k: np.concatenate([Dp[k], Di[k]]) for k in ('t_ms', 'dia', 'X', 'd1', 'valido1')}
    ajeno = (D['t_ms'] // 86_400_000) != D['dia'].astype('datetime64[D]').astype(np.int64)          # fila 24:00 de un dia = 00:00 del siguiente
    o = np.lexsort((ajeno, D['t_ms'])); D = {k: v[o] for k, v in D.items()}; unico = np.r_[True, np.diff(D['t_ms']) > 0]; D = {k: v[unico] for k, v in D.items()}   # se conserva la fila del propio dia
    assert len(pares) == 146 and len(imp) == 145
    X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
    nom = np.array([str(n)[:10] for n in S['nombres']]); cand = S['ok'] & S['lab']; dd = S['dcod']
    tr = np.flatnonzero(nom <= CORTE_ENTR); va = np.flatnonzero((nom >= VAL_DESDE) & (nom <= VAL_HASTA)); te = np.flatnonzero(nom >= TEST_DESDE)
    return X, S, nom, cand, dd, tr, va, te
modo = sys.argv[1]
if modo == 'manifiesto':
    X, S, nom, cand, dd, tr, va, te = cargar_todo(); man = {'dias_validos_total': int(len(nom)), 'embargo_dias_presentes': [d for d in EMBARGO if d in set(nom)], 'tramos': {}}
    for n, idx in (('entrenamiento', tr), ('validacion', va), ('prueba', te)):
        pares = int(sum(1 for i in idx if (np.datetime64(nom[i]) - np.datetime64('2023-05-16')).astype(int) % 2 == 0))
        man['tramos'][n] = {'dias': int(len(idx)), 'dias_pares': pares, 'dias_intercalados': int(len(idx)) - pares, 'desde': nom[idx[0]], 'hasta': nom[idx[-1]], 'filas_elegibles': int((cand & np.isin(dd, idx)).sum())}
    man['suma_tramos_mas_embargo'] = sum(v['dias'] for v in man['tramos'].values()) + len(man['embargo_dias_presentes'])
    json.dump(man, open(f'{OUT}/manifiesto.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(man, ensure_ascii=False, indent=1)); sys.exit(0)
import brazos as BZ, tialif_2h as T2, h1min_tia as HT
from sklearn.metrics import roc_auc_score
if modo == 'entrenar':
    brazo, sem = sys.argv[2], int(sys.argv[3]); hilos = int(sys.argv[4]) if len(sys.argv) > 4 else 14; torch.set_num_threads(hilos)
    MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4; D_OUT = f'{OUT}/{brazo}_s{sem}'; os.makedirs(D_OUT, exist_ok=True)
    if os.path.exists(D_OUT + '/FIN.json'): print('ya terminado:', D_OUT); sys.exit(0)
    cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}; L = int(P['lote']); nv = int(P['ventanas'])
    X, S, nom, cand, dd, tr, va, te = cargar_todo(); f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr, va)); t0 = time.time()
    rng0 = np.random.default_rng(int(P['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
    fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False)); np.save(D_OUT + '/filas_validacion.npy', fv); np.savez(D_OUT + '/escalado.npz', mu=mu, sd=sd)
    Yt, Mt = torch.from_numpy(S['Y']), torch.from_numpy(S['M']); torch.manual_seed(sem); red = BZ.hacer_red(brazo, T); npar = BZ.parametros(red)
    n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR); rng = np.random.default_rng(sem + 11)
    off = np.arange(-T + 1, 1)[None, :]; mejor, est, ep_mejor, ref_mat, sin, hist, ep0 = 1e9, None, None, 1e9, 0, [], 0; motivo = 'tope'; CK = D_OUT + '/ckpt.pt'
    if os.path.exists(CK):
        ck = torch.load(CK, map_location='cpu', weights_only=False); red.load_state_dict(ck['red']); opt.load_state_dict(ck['opt']); rng.bit_generator.state = ck['rng']
        mejor, est, ep_mejor, ref_mat, sin, hist, ep0 = ck['mejor'], ck['est'], ck['ep_mejor'], ck['ref_mat'], ck['sin'], ck['hist'], ck['ep']; log('REANUDA desde la epoca', ep0)
    log(f'todos los dias | {brazo}: {npar:,} parametros | semilla {sem} | entrenamiento {len(tr)} dias ({len(f_tr):,} filas) | validacion {len(va)} dias')
    for ep in range(ep0, TOPE):
        red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
        for j in range(0, nv, L):
            qb = q[j:j + L]; w_ = qb[:, None] + off; opt.zero_grad()
            lo = HT.perdida_mascara(red, TM.ventanas(X, qb, T), Yt[w_], Mt[w_], wn, wp, True); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); red.attn.proyectar(); Ls += float(lo.detach()) * len(qb); nb += len(qb)
        lv, pv = TM.bce_val(red, X, fv, Yt, T); av = TM.auc(S['Y'][fv], pv); hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - t_e, 1)})
        if lv < mejor: mejor, est, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
        if lv < ref_mat - MEJORA_MAT: ref_mat, sin = lv, 0
        else: sin += 1
        torch.save({'red': red.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'mejor': mejor, 'est': est, 'ep_mejor': ep_mejor, 'ref_mat': ref_mat, 'sin': sin, 'hist': hist, 'ep': ep + 1}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
        log(f"ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_mejor} ({mejor:.5f}) | sin mejora material {sin} | {time.time()-t_e:.0f}s")
        if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
    torch.save(est, D_OUT + '/pesos.pt')
    json.dump({'brazo': brazo, 'semilla': sem, 'parametros': npar, 'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'bce_val_mejor': mejor, 'auc_val_mejor': hist[ep_mejor - 1]['auc_val'], 'motivo_parada': motivo, 'historial': hist,
               'dias_entrenamiento': int(len(tr)), 'dias_validacion': int(len(va)), 'tiempo_total_s': round(time.time() - t0, 1), 'hilos': hilos}, open(D_OUT + '/FIN.json', 'w', encoding='utf-8'), indent=1)
    log(f"FIN | epocas {len(hist)} | mejor epoca {ep_mejor} | auc_val {hist[ep_mejor - 1]['auc_val']:.4f} | parada: {motivo}")
elif modo == 'evaluar':
    hilos = int(sys.argv[2]) if len(sys.argv) > 2 else 8; n_sem = int(sys.argv[3]) if len(sys.argv) > 3 else 5; torch.set_num_threads(hilos); BR = ('A', 'S', 'Sp')
    SEMS = [20261022, 20262022, 20263022, 20264022, 20265022][:n_sem]
    faltan = [f'{b}_s{s_}' for b in BR for s_ in SEMS if not os.path.exists(f'{OUT}/{b}_s{s_}/FIN.json')]
    if faltan: sys.exit(f'FALTAN ENTRENAMIENTOS: {faltan} (no se puntua la prueba)')
    X, S, nom, cand, dd, tr, va, te = cargar_todo(); esc = np.load(f'{OUT}/A_s{SEMS[0]}/escalado.npz'); TM.aplicar_escalado(X, esc['mu'], esc['sd'], TM.CLIP_Z, en_sitio=True)
    for b in BR:
        for s_ in SEMS: assert np.allclose(np.load(f'{OUT}/{b}_s{s_}/escalado.npz')['mu'], esc['mu']), 'escalado distinto entre redes'
    f_te = np.flatnonzero(cand & np.isin(dd, te)); fte = np.sort(np.random.default_rng(SEM_MUESTREO).choice(f_te, min(N_PRUEBA, len(f_te)), replace=False)); y = S['Y'][fte]; dia = dd[fte]
    pun_s, hashes = {}, {}
    for b in BR:
        for s_ in SEMS:
            ruta = f'{OUT}/{b}_s{s_}/pesos.pt'; hashes[f'{b}_s{s_}'] = hashlib.sha256(open(ruta, 'rb').read()).hexdigest(); red = BZ.hacer_red(b, T); red.load_state_dict(torch.load(ruta, map_location='cpu'), strict=True); pun_s[(b, s_)] = TM.predecir(red, X, fte, T); log(b, s_, 'puntuado')
    pun = {b: np.mean([pun_s[(b, s_)] for s_ in SEMS], 0) for b in BR}
    auc = {b: TM.auc(y, pun[b]) for b in BR}; auc_sem = {b: [TM.auc(y, pun_s[(b, s_)]) for s_ in SEMS] for b in BR}; bt = TM.bootstrap_dias(pun, y, dia, B_BOOT, SEM_MUESTREO, ref='A')
    du = np.unique(dia); cal = np.array([(np.datetime64(nom[d]) - np.datetime64(nom[du[0]])).astype(int) for d in du]); blq = cal // 7; ub = np.unique(blq); pos = np.searchsorted(du, dia); bpos = np.searchsorted(ub, blq)[pos]
    prep = {b: TM.preparar_auc(pun[b].astype(np.float64), y) for b in BR}; r = np.random.default_rng(SEM_MUESTREO); dS, dSp = [], []
    for _ in range(B_BOOT):
        w = np.bincount(r.integers(0, len(ub), len(ub)), minlength=len(ub))[bpos]; a_ = TM.auc_w(prep['A'], w); dS.append(a_ - TM.auc_w(prep['S'], w)); dSp.append(a_ - TM.auc_w(prep['Sp'], w))
    ic = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    par = np.array([(np.datetime64(nom[d]) - np.datetime64('2023-05-16')).astype(int) % 2 == 0 for d in dia]); sub = {}
    for nombre, m in (('solo_dias_pares', par), ('solo_dias_intercalados', ~par)):
        a2 = {b: TM.auc(y[m], pun[b][m]) for b in BR}; sub[nombre] = {'filas': int(m.sum()), 'auc_ensamble': a2, 'A_menos_S': a2['A'] - a2['S'], 'A_menos_Sp': a2['A'] - a2['Sp']}
    res = {'protocolo': 'PREREG_TODOS_LOS_DIAS.md (con la Enmienda 1: cinco semillas)', 'semillas_redes': SEMS, 'semilla_muestreo_y_bootstrap': SEM_MUESTREO, 'replicas': B_BOOT, 'filas_elegibles_prueba': int(len(f_te)), 'filas_evaluadas': int(len(fte)), 'dias_prueba': int(len(np.unique(dia))),
           'bloques_7_dias': int(len(ub)), 'proporcion_subidas': float(y.mean()), 'auc_ensamble': auc, 'auc_por_semilla': auc_sem, 'A_menos_S': auc['A'] - auc['S'], 'A_menos_S_ic95_dias': bt['dif_S_ic'], 'A_menos_S_ic95_bloques_7d': ic(dS),
           'A_menos_S_semillas_positivas': int(sum(a_ > b_ for a_, b_ in zip(auc_sem['A'], auc_sem['S']))), 'A_menos_Sp': auc['A'] - auc['Sp'], 'A_menos_Sp_ic95_dias': bt['dif_Sp_ic'], 'A_menos_Sp_ic95_bloques_7d': ic(dSp),
           'A_menos_Sp_semillas_positivas': int(sum(a_ > b_ for a_, b_ in zip(auc_sem['A'], auc_sem['Sp']))), 'por_tipo_de_dia': sub, 'sha256_pesos': hashes}
    json.dump(res, open(f'{OUT}/TODOS_RESULTADO.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); log('FIN', json.dumps({k: res[k] for k in ('auc_ensamble', 'A_menos_S', 'A_menos_Sp')}))
