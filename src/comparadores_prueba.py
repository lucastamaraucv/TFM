"""Comparadores (arboles de gradiente de profundidad 4 y 6, LSTM y GRU) en las 200 000 filas de la prueba ampliada, con las mismas condiciones que A, S y Sp.
Protocolo: C:/tscmp/out/todos_comparadores/PROTOCOLO_COMPARADORES_EN_PRUEBA.md (redactado el 14/12/2026 antes de entrenar y de puntuar la prueba).
Modos:
  entrenar <LSTM|GRU> <semilla> [hilos]   entrena una red (receta del 02/12/2026) con el panel de todos los dias; NO puntua la prueba
  arboles [hilos]                         entrena los arboles de profundidad 4 y 6 con todas las filas elegibles del entrenamiento; NO puntua la prueba
  evaluar                                 puntua la prueba UNA vez (se niega si falta algun entrenamiento) y compara con el ensamble de A
"""
import sys, os, json, time, hashlib, glob
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np
import torch
import torch.nn.functional as F
import comparadores as CP
import tia1s_modelo as TM
import tialif_2h as T2

T = 32; OUT = 'C:/tscmp/out/todos_comparadores'; REF = 'C:/tscmp/out/todos'; os.makedirs(OUT, exist_ok=True)
SEMILLAS = [20261022, 20262022, 20263022, 20264022, 20265022]; SEM_MUESTREO = 20261201; N_PRUEBA = 200_000; B_BOOT = 10_000
CORTE_ENTR, VAL_DESDE, VAL_HASTA, TEST_DESDE = '2023-12-10', '2023-12-12', '2024-01-13', '2024-01-15'
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)


def cargar_todo():
    """Igual que todos_los_dias.cargar_todo (mismos dias, mismos cortes)."""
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


def preparar():
    """Carga el panel, escala con el entrenamiento y comprueba que escalado y filas de validacion son los de A."""
    cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}
    X, S, nom, cand, dd, tr, va, te = cargar_todo()
    f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr, va))
    rng0 = np.random.default_rng(int(P['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
    fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
    ref_fv = np.load(f'{REF}/A_s{SEMILLAS[0]}/filas_validacion.npy'); assert np.array_equal(fv, ref_fv), 'las filas de validacion NO coinciden con las de A'
    esc = np.load(f'{REF}/A_s{SEMILLAS[0]}/escalado.npz'); assert np.allclose(esc['mu'], mu) and np.allclose(esc['sd'], sd), 'el escalado NO coincide con el de A'
    return P, X, S, nom, cand, dd, tr, va, te, f_tr, f_va, fv


def entrenar(nombre, sem, hilos):
    D_OUT = f'{OUT}/{nombre}_s{sem}'; os.makedirs(D_OUT, exist_ok=True)
    if os.path.exists(D_OUT + '/FIN.json'):
        print('ya terminado, se omite:', D_OUT); return
    torch.set_num_threads(hilos); t0 = time.time()
    P, X, S, nom, cand, dd, tr, va, te, f_tr, f_va, fv = preparar(); L = int(P['lote']); nv = int(P['ventanas']); MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4
    Yt = torch.from_numpy(S['Y']); torch.manual_seed(sem); red = CP.hacer_comparador(nombre); npar = CP.parametros(red)
    n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
    opt = torch.optim.AdamW(red.parameters(), lr=T2.LR, weight_decay=T2.WD); rng = np.random.default_rng(sem + 11)
    perdida = lambda z, y: (-(wp * y * F.logsigmoid(z) + wn * (1 - y) * F.logsigmoid(-z))).mean()
    mejor, est, ep_mejor, ref_mat, sin, hist, motivo = 1e9, None, None, 1e9, 0, [], 'tope'; CK = D_OUT + '/ckpt.pt'; ep0 = 0
    if os.path.exists(CK):
        ck = torch.load(CK, map_location='cpu', weights_only=False); red.load_state_dict(ck['red']); opt.load_state_dict(ck['opt']); rng.bit_generator.state = ck['rng']
        mejor, est, ep_mejor, ref_mat, sin, hist, ep0 = ck['mejor'], ck['est'], ck['ep_mejor'], ck['ref_mat'], ck['sin'], ck['hist'], ck['ep']; log('REANUDA desde la epoca', ep0)
    log(f'{nombre} s{sem}: {npar:,} parametros | entrenamiento {len(tr)} dias ({len(f_tr):,} filas) | validacion {len(va)} dias | hilos {hilos}')
    for ep in range(ep0, TOPE):
        red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
        for j in range(0, nv, L):
            qb = q[j:j + L]; opt.zero_grad(); lo = perdida(red(TM.ventanas(X, qb, T)), Yt[torch.from_numpy(qb)]); lo.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); Ls += float(lo.detach()) * len(qb); nb += len(qb)
        lv, pv = TM.bce_val(red, X, fv, Yt, T); av = TM.auc(S['Y'][fv], pv)
        hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - t_e, 1)})
        if lv < mejor: mejor, est, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
        if lv < ref_mat - MEJORA_MAT: ref_mat, sin = lv, 0
        else: sin += 1
        torch.save({'red': red.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'mejor': mejor, 'est': est, 'ep_mejor': ep_mejor, 'ref_mat': ref_mat, 'sin': sin, 'hist': hist, 'ep': ep + 1}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
        log(f"[{nombre} s{sem}] ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_mejor} | sin mejora {sin} | {time.time()-t_e:.0f}s")
        if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
    torch.save(est, D_OUT + '/pesos.pt')
    json.dump({'comparador': nombre, 'semilla': sem, 'parametros': npar, 'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'bce_val_mejor': mejor, 'auc_val_mejor': hist[ep_mejor - 1]['auc_val'], 'motivo_parada': motivo,
               'historial': hist, 'dias_entrenamiento': int(len(tr)), 'dias_validacion': int(len(va)), 'tiempo_total_s': round(time.time() - t0, 1), 'hilos': hilos}, open(D_OUT + '/FIN.json', 'w', encoding='utf-8'), indent=1)
    log(f"FIN {nombre} s{sem} | epocas {len(hist)} | mejor epoca {ep_mejor} | auc_val {hist[ep_mejor - 1]['auc_val']:.4f} | parada: {motivo} | {time.time()-t0:.0f}s")


def arboles(hilos):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    os.environ['OMP_NUM_THREADS'] = str(hilos)
    P, X, S, nom, cand, dd, tr, va, te, f_tr, f_va, fv = preparar(); Y = S['Y']; Xtr, ytr = X[f_tr], Y[f_tr]; Xv, yv = X[fv], Y[fv]
    for nombre, prof, it in (('GBM4', 4, 150), ('GBM6', 6, 300)):
        D_OUT = f'{OUT}/{nombre}'; os.makedirs(D_OUT, exist_ok=True)
        if os.path.exists(D_OUT + '/FIN.json'): print('ya terminado, se omite:', D_OUT); continue
        t0 = time.time(); m = HistGradientBoostingClassifier(max_depth=prof, max_iter=it, learning_rate=0.1, random_state=20261209, early_stopping=False).fit(Xtr, ytr)
        a = TM.auc(yv, m.predict_proba(Xv)[:, 1]); joblib.dump(m, D_OUT + '/modelo.joblib')
        json.dump({'modelo': nombre, 'max_depth': prof, 'max_iter': it, 'learning_rate': 0.1, 'random_state': 20261209, 'filas_entrenamiento': int(len(f_tr)), 'auc_val': float(a), 'tiempo_s': round(time.time() - t0, 1)}, open(D_OUT + '/FIN.json', 'w', encoding='utf-8'), indent=1)
        log(f'FIN {nombre} | filas entrenamiento {len(f_tr):,} | auc_val {a:.5f} | {time.time()-t0:.0f}s')


def evaluar(hilos):
    import joblib
    torch.set_num_threads(hilos)
    faltan = [f'{n}_s{s}' for n in ('LSTM', 'GRU') for s in SEMILLAS if not os.path.exists(f'{OUT}/{n}_s{s}/FIN.json')] + [n for n in ('GBM4', 'GBM6') if not os.path.exists(f'{OUT}/{n}/FIN.json')]
    if faltan: sys.exit(f'FALTAN ENTRENAMIENTOS: {faltan} (no se puntua la prueba)')
    P, X, S, nom, cand, dd, tr, va, te, f_tr, f_va, fv = preparar()
    f_te = np.flatnonzero(cand & np.isin(dd, te)); fte = np.sort(np.random.default_rng(SEM_MUESTREO).choice(f_te, min(N_PRUEBA, len(f_te)), replace=False)); y = S['Y'][fte]; dia = dd[fte]
    ens = np.load(f'{REF}/ENSAMBLES_FILAS_R83.npz'); assert np.array_equal(ens['filas'], fte) and np.array_equal(ens['etiquetas'], y) and np.array_equal(ens['dias'], dia), 'las filas de prueba NO coinciden con las del ensamble de A'
    pun = {'A': ens['atencion'].astype(np.float64)}; auc_sem = {}; sha = {}
    for n in ('LSTM', 'GRU'):
        ps = []
        for s in SEMILLAS:
            ruta = f'{OUT}/{n}_s{s}/pesos.pt'; sha[f'{n}_s{s}'] = hashlib.sha256(open(ruta, 'rb').read()).hexdigest(); red = CP.hacer_comparador(n); red.load_state_dict(torch.load(ruta, map_location='cpu'), strict=True)
            ps.append(TM.predecir(red, X, fte, T)); auc_sem[f'{n}_s{s}'] = TM.auc(y, ps[-1]); log(n, s, round(auc_sem[f'{n}_s{s}'], 5))
        pun[n] = np.mean(ps, 0).astype(np.float64)
    for n in ('GBM4', 'GBM6'):
        ruta = f'{OUT}/{n}/modelo.joblib'; sha[n] = hashlib.sha256(open(ruta, 'rb').read()).hexdigest(); pun[n] = joblib.load(ruta).predict_proba(X[fte])[:, 1].astype(np.float64)
    auc = {k: TM.auc(y, v) for k, v in pun.items()}; bt = TM.bootstrap_dias(pun, y, dia, B_BOOT, SEM_MUESTREO, ref='A')
    du = np.unique(dia); cal = np.array([(np.datetime64(nom[d]) - np.datetime64(nom[du[0]])).astype(int) for d in du]); blq = cal // 7; ub = np.unique(blq); pos = np.searchsorted(du, dia); bpos = np.searchsorted(ub, blq)[pos]
    prep = {k: TM.preparar_auc(v, y) for k, v in pun.items()}; r = np.random.default_rng(SEM_MUESTREO); dif_bl = {k: [] for k in pun if k != 'A'}
    for _ in range(B_BOOT):
        w = np.bincount(r.integers(0, len(ub), len(ub)), minlength=len(ub))[bpos]; a_ = TM.auc_w(prep['A'], w)
        for k in dif_bl: dif_bl[k].append(a_ - TM.auc_w(prep[k], w))
    ic = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    auc_val = {n: [json.load(open(f'{OUT}/{n}_s{s}/FIN.json'))['auc_val_mejor'] for s in SEMILLAS] for n in ('LSTM', 'GRU')}
    auc_val.update({n: json.load(open(f'{OUT}/{n}/FIN.json'))['auc_val'] for n in ('GBM4', 'GBM6')})
    res = {'protocolo': 'PROTOCOLO_COMPARADORES_EN_PRUEBA.md (14/12/2026)', 'filas_evaluadas': int(len(fte)), 'dias_prueba': int(len(du)), 'semilla_muestreo_y_bootstrap': SEM_MUESTREO, 'replicas': B_BOOT, 'bloques_7_dias': int(len(ub)),
           'auc_prueba': auc, 'auc_prueba_por_semilla': auc_sem, 'auc_validacion': auc_val, 'A_menos_comparador': {k: auc['A'] - auc[k] for k in auc if k != 'A'},
           'ic95_dias': {k: bt[f'dif_{k}_ic'] for k in auc if k != 'A'}, 'ic95_bloques_7d': {k: ic(v) for k, v in dif_bl.items()}, 'fraccion_replicas_dif_menor_o_igual_0': {k: bt[f'dif_{k}_frac_rep_menor_o_igual_0'] for k in auc if k != 'A'}, 'sha256_modelos': sha}
    json.dump(res, open(f'{OUT}/COMPARADORES_PRUEBA_RESULTADO.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); log('FIN', json.dumps({'auc_prueba': auc, 'A_menos': res['A_menos_comparador']}))


if __name__ == '__main__':
    modo = sys.argv[1]
    if modo == 'entrenar': entrenar(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif modo == 'arboles': arboles(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif modo == 'evaluar': evaluar(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else: sys.exit(__doc__)
