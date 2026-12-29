"""R47: entrena A3 (copia de entrenar_r43.py; solo cambian rutas, sello y la red) con la MISMA tuberia que C:/tscmp/src/todos_los_dias.py (modo entrenar): mismo panel, mismos cortes, escalado, filas de parada, receta, reglas de parada y checkpoint.
Diferencias declaradas: (1) solo se leen dias <= 2024-01-14 (la prueba, desde 2024-01-15, NO se abre); (2) la red sale de variantes_r47; (3) salida en C:/tscmp/out/ext_r47.
Uso: python -B -X utf8 entrenar_r47.py A3 <semilla> [hilos] [max_epocas_humo]"""
import sys, os, json, time, glob
sys.path[:0] = ['C:/tscmp/ext_r47', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np, torch
import tia1s_modelo as TM
import tialif_2h as T2, h1min_tia as HT
import variantes_r47 as V
import sellar_r47 as SE
T = 32; OUT = 'C:/tscmp/out/ext_r47'; HASTA = '2024-01-14'
CORTE_ENTR, VAL_DESDE, VAL_HASTA = '2023-12-10', '2023-12-12', '2024-01-13'
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)


def cargar():
    TM.DIR_NPZ = 'C:/datos_tslif/seg_fase0'; pares = [d for d in TM._npz_lista() if str(d)[:10] <= HASTA]; Dp = TM._npz_cargar(pares)
    TM.DIR_NPZ = 'C:/datos_tslif/seg_impares'; imp = [d for d in sorted(os.path.basename(f)[:10] for f in glob.glob('C:/datos_tslif/seg_impares/*.npz')) if d <= HASTA]; Di = TM._npz_cargar(imp)
    D = {k: np.concatenate([Dp[k], Di[k]]) for k in ('t_ms', 'dia', 'X', 'd1', 'valido1')}
    ajeno = (D['t_ms'] // 86_400_000) != D['dia'].astype('datetime64[D]').astype(np.int64)
    o = np.lexsort((ajeno, D['t_ms'])); D = {k: v[o] for k, v in D.items()}; unico = np.r_[True, np.diff(D['t_ms']) > 0]; D = {k: v[unico] for k, v in D.items()}
    X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
    nom = np.array([str(n)[:10] for n in S['nombres']]); assert max(nom.tolist()) <= HASTA, 'se cargo un dia posterior al limite'
    cand = S['ok'] & S['lab']; dd = S['dcod']
    return X, S, nom, cand, dd, np.flatnonzero(nom <= CORTE_ENTR), np.flatnonzero((nom >= VAL_DESDE) & (nom <= VAL_HASTA))


if __name__ == '__main__':
    var, sem = sys.argv[1], int(sys.argv[2]); hilos = int(sys.argv[3]) if len(sys.argv) > 3 else 14; humo = int(sys.argv[4]) if len(sys.argv) > 4 else None
    assert var in V.VARIANTES; torch.set_num_threads(hilos)
    if humo is None and not SE.verificar(): log('ABORTA_SELLO el sello SHA-256 no coincide'); sys.exit(4)
    MIN_EP, PACIENCIA, TOPE, MEJORA_MAT = 24, 10, 80, 1e-4
    if humo: TOPE = humo
    D_OUT = OUT + ('_humo' if humo else '') + f'/{var}_s{sem}'; os.makedirs(D_OUT, exist_ok=True)
    if os.path.exists(D_OUT + '/FIN.json'): print('ya terminado:', D_OUT); sys.exit(0)
    cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}; L = int(P['lote']); nv = int(P['ventanas'])
    t0 = time.time(); X, S, nom, cand, dd, tr, va = cargar(); f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr, va))
    rng0 = np.random.default_rng(int(P['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
    fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
    ref = 'C:/tscmp/out/todos/A_s20261022'                                                       # control de identidad con la tuberia original
    e0 = np.load(ref + '/escalado.npz')
    todas_ok = all(np.array_equal(fv, np.load(f'C:/tscmp/out/todos/A_s{q}/filas_validacion.npy')) and np.allclose(mu, np.load(f'C:/tscmp/out/todos/A_s{q}/escalado.npz')['mu'], rtol=1e-6, atol=0) and np.allclose(sd, np.load(f'C:/tscmp/out/todos/A_s{q}/escalado.npz')['sd'], rtol=1e-6, atol=0) for q in (20261022, 20262022, 20263022, 20264022, 20265022))
    if not (todas_ok and np.array_equal(fv, np.load(ref + '/filas_validacion.npy')) and np.allclose(mu, e0['mu']) and np.allclose(sd, e0['sd']) and len(tr) == 204 and len(va) == 28 and len(f_va) == 861700):
        log('ABORTA_IDENTIDAD filas de parada, escalado o tamanos distintos a la tuberia original'); sys.exit(4)
    log('IDENTIDAD_OK filas de parada y escalado coinciden con los de las CINCO A originales (rtol 1e-6)')
    np.save(D_OUT + '/filas_validacion.npy', fv); np.savez(D_OUT + '/escalado.npz', mu=mu, sd=sd)
    Yt, Mt = torch.from_numpy(S['Y']), torch.from_numpy(S['M']); torch.manual_seed(sem); red = V.hacer_red(var, T); npar = V.parametros(red)
    n_pos = float(S['Y'][f_tr].sum()); wn, wp = len(f_tr) / (2.0 * (len(f_tr) - n_pos)), len(f_tr) / (2.0 * n_pos)
    din = [p for n, p in red.named_parameters() if n.split('.')[-1] in T2.DIN]; sin_wd = [p for n, p in red.named_parameters() if '.w_q.' in n or '.w_k.' in n]
    ids = {id(p) for p in din + sin_wd}; resto = [p for p in red.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{'params': din + sin_wd, 'weight_decay': 0.0}, {'params': resto, 'weight_decay': T2.WD}], lr=T2.LR); rng = np.random.default_rng(sem + 11)
    ids_opt = [id(q_) for g_ in opt.param_groups for q_ in g_['params']]
    if not (len(ids_opt) == len(set(ids_opt)) == len(list(red.parameters()))): log('ABORTA_GRUPOS parametros repetidos o ausentes en los grupos de AdamW'); sys.exit(4)
    if var == 'A3': log('w_lect en el grupo con weight_decay =', [g_['weight_decay'] for g_ in opt.param_groups if any(q_ is red.w_lect for q_ in g_['params'])])
    off = np.arange(-T + 1, 1)[None, :]; mejor, est, ep_mejor, ref_mat, sin, hist, ep0 = 1e9, None, None, 1e9, 0, [], 0; motivo = 'tope'; CK = D_OUT + '/ckpt.pt'
    if os.path.exists(CK):
        ck = torch.load(CK, map_location='cpu', weights_only=False); red.load_state_dict(ck['red']); opt.load_state_dict(ck['opt']); rng.bit_generator.state = ck['rng']; torch.set_rng_state(ck['rng_torch'])
        mejor, est, ep_mejor, ref_mat, sin, hist, ep0 = ck['mejor'], ck['est'], ck['ep_mejor'], ck['ref_mat'], ck['sin'], ck['hist'], ck['ep']; log('REANUDA desde la epoca', ep0)
    log(f'R47 | {var}: {npar:,} parametros | semilla {sem} | entrenamiento {len(tr)} dias ({len(f_tr):,} filas) | validacion {len(va)} dias | hilos {hilos}')
    if ep0 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; ep0 = TOPE                 # al reanudar, si ya se cumplio la parada no se entrena otra epoca
    for ep in range(ep0, TOPE):
        if os.path.exists(OUT + '/STOP_ALL') or os.path.exists(OUT + f'/STOP_{var}'): log('DETENIDA_POR_STOP (reanudable desde el checkpoint)'); sys.exit(6)
        red.train(); t_e = time.time(); q = rng.choice(f_tr, nv, replace=False); Ls, nb = 0.0, 0
        for j in range(0, nv, L):
            qb = q[j:j + L]; w_ = qb[:, None] + off; opt.zero_grad()
            lo = HT.perdida_mascara(red, TM.ventanas(X, qb, T), Yt[w_], Mt[w_], wn, wp, True)
            if not torch.isfinite(lo): log('ABORTA_NAN perdida no finita'); sys.exit(3)
            lo.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); T2.proyectar_schur(red); red.attn.proyectar(); Ls += float(lo.detach()) * len(qb); nb += len(qb)
        lv, pv = TM.bce_val(red, X, fv, Yt, T); av = TM.auc(S['Y'][fv], pv)
        if not np.isfinite(lv) or not all(bool(torch.isfinite(q_).all()) for q_ in red.parameters()): log('ABORTA_NAN bce_val o parametros no finitos'); sys.exit(3)
        hist.append({'ep': ep + 1, 'loss_tr': Ls / nb, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - t_e, 1)})
        if lv < mejor: mejor, est, ep_mejor = lv, {k: v.clone() for k, v in red.state_dict().items()}, ep + 1
        if lv < ref_mat - MEJORA_MAT: ref_mat, sin = lv, 0
        else: sin += 1
        torch.save({'red': red.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'rng_torch': torch.get_rng_state(), 'mejor': mejor, 'est': est, 'ep_mejor': ep_mejor, 'ref_mat': ref_mat, 'sin': sin, 'hist': hist, 'ep': ep + 1}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
        log(f"ep {ep+1:2d} loss_tr {Ls/nb:.5f} bce_val {lv:.5f} auc_val {av:.4f} | mejor {ep_mejor} ({mejor:.5f}) | sin mejora material {sin} | {time.time()-t_e:.0f}s")
        if ep + 1 >= MIN_EP and sin >= PACIENCIA: motivo = 'paciencia'; break
    torch.save(est, D_OUT + '/pesos.pt.tmp'); os.replace(D_OUT + '/pesos.pt.tmp', D_OUT + '/pesos.pt')
    import hashlib; sha_pesos = hashlib.sha256(open(D_OUT + '/pesos.pt', 'rb').read()).hexdigest(); fin = {'variante': var, 'semilla': sem, 'parametros': npar, 'epocas_hechas': len(hist), 'mejor_epoca': ep_mejor, 'bce_val_mejor': mejor, 'auc_val_mejor': hist[ep_mejor - 1]['auc_val'], 'motivo_parada': motivo, 'historial': hist,
               'dias_entrenamiento': int(len(tr)), 'dias_validacion': int(len(va)), 'tiempo_total_s': round(time.time() - t0, 1), 'hilos': hilos, 'sha256_pesos': sha_pesos}
    json.dump(fin, open(D_OUT + '/FIN.json.tmp', 'w', encoding='utf-8'), indent=1); os.replace(D_OUT + '/FIN.json.tmp', D_OUT + '/FIN.json')
    log(f"FIN | {var} s{sem} | epocas {len(hist)} | mejor epoca {ep_mejor} | auc_val {hist[ep_mejor - 1]['auc_val']:.4f} | parada: {motivo}")
