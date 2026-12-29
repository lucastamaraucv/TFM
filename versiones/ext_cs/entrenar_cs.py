"""CS, CS-R y CS-B en BTC (protocolo 00_protocolo_cs.md). Mismo panel, cortes, escalado, filas de parada, lotes y receta que TS-LIF-CTX (ext_ctx/entrenar_ctx.py). La prueba congelada no se abre (dias <= 2024-01-13).
Diferencias declaradas: (1) la red y su perdida (red_cs); (2) calibracion inicial de los sesgos del presente con 2 048 filas de entrenamiento y generador propio (semilla + 17); (3) 60 epocas FIJAS, sin parada por paciencia; se queda la EMA con menor BCE de parada, y en caso de empate la primera.
Uso: python -B -X utf8 entrenar_cs.py <CS|CS-R|CS-B> <semilla> [epocas_humo]"""
import sys, os, json, time, copy, hashlib
sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, torch
import comun_cs as K, entrenar_ctx as C, red_cs as N, red_ctx as R, tia1s_modelo as TM, tialif_2h as T2
OUT, EPOCAS, HILOS, FQ = K.O, K.EPOCAS, 4, 'C:/tscmp/ext_cs/cuantiles_cs.npy'; log = C.log
def cuantiles(X, f): return np.quantile(X[f].astype(np.float64), np.linspace(.01, .99, 9), axis=0, method='linear').T.astype(np.float32)


if __name__ == '__main__':
    import entrenar_r77 as E, sellar_cs as SE
    brazo, sem = sys.argv[1], int(sys.argv[2]); humo = int(sys.argv[3]) if len(sys.argv) > 3 else 0; assert brazo in N.MODOS and sem in C.SEMS; torch.set_num_threads(HILOS)
    if not humo and not SE.verificar(): log('ABORTA_SELLO'); sys.exit(4)
    D = os.environ.get('CS_HUMO_DIR', OUT + '_humo') + f'/{brazo}_s{sem}' if humo else OUT + f'/{brazo}_s{sem}'; os.makedirs(D, exist_ok=True); TOPE = humo or EPOCAS
    if os.path.exists(D + '/FIN.json'): print('ya terminado', D); sys.exit(0)
    P = {**TM.DEFECTO, **json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))['parametros']}; L, nv = int(P['lote']), int(P['ventanas']); assert (L, nv) == (128, 24576)
    t0 = time.time(); X, S, nom, cand, dd, tr, va = E.cargar(); f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr, va)); rng0 = np.random.default_rng(int(P['semilla']))
    mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True); fv = np.sort(rng0.choice(f_va, int(P['n_val']), replace=False)); ref = 'C:/tscmp/out/todos/A_s20261022'; e0 = np.load(ref + '/escalado.npz')
    if not (np.array_equal(fv, np.load(ref + '/filas_validacion.npy')) and np.allclose(mu, e0['mu'], rtol=1e-6, atol=0) and np.allclose(sd, e0['sd'], rtol=1e-6, atol=0) and (len(f_tr), len(f_va)) == (4035089, 861700)): log('ABORTA_IDENTIDAD'); sys.exit(4)
    q = np.load(FQ)
    if not np.array_equal(cuantiles(X, f_tr), q): log('ABORTA_CUANTILES'); sys.exit(4)
    y = S['Y']; Yt = torch.from_numpy(y); npos = float(y[f_tr].sum()); n = len(f_tr); wn, wp = n / (2 * (n - npos)), n / (2 * npos)
    torch.manual_seed(sem); red = N.hacer(brazo, q); red.calibrar(torch.from_numpy(X[np.sort(np.random.default_rng(sem + 17).choice(f_tr, 2048, replace=False))])); ema = copy.deepcopy(red); NP = list(red.named_parameters())
    opt = torch.optim.AdamW([{'params': [p for k, p in NP if C.sin_wd(k, p)], 'weight_decay': 0.}, {'params': [p for k, p in NP if not C.sin_wd(k, p)], 'weight_decay': T2.WD}], lr=T2.LR); rng = np.random.default_rng(sem + 11); mejor, est, em, hist, e_ini = 1e9, None, None, [], 0; CK = D + '/ckpt.pt'; IDE = {'brazo': brazo, 'semilla': sem, 'manifiesto': K.manifiesto()}
    if os.path.exists(CK):
        c = torch.load(CK, map_location='cpu', weights_only=False)
        if c['id'] != IDE or len(c['e'][3]) != c['e'][4]: log('ABORTA_CHECKPOINT de otra corrida o de otro sello'); sys.exit(3)
        red.load_state_dict(c['red']); ema.load_state_dict(c['ema']); opt.load_state_dict(c['opt']); rng.bit_generator.state = c['rng']; mejor, est, em, hist, e_ini = c['e']; log('REANUDA', e_ini)
    log(f'CS-BTC | {brazo} {sum(p.numel() for p in red.parameters()):,} parametros | s{sem} | hilos {HILOS} | epocas {TOPE}')
    for ep in range(e_ini, TOPE):
        if os.path.exists(OUT + '/STOP_ALL'): log('DETENIDA_POR_STOP (reanudable)'); sys.exit(6)
        red.train(); te = time.time(); f = rng.choice(f_tr, nv, replace=False); Ls = 0.
        for j in range(0, nv, L):
            qb = f[j:j + L]; xb, yb = TM.ventanas(X, qb, C.T), Yt[torch.from_numpy(qb)]; opt.zero_grad(); lo = N.perdida_cs(red, xb, yb, wn, wp)
            if not torch.isfinite(lo): log('ABORTA_NAN'); sys.exit(3)
            lo.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), T2.CLIP); opt.step(); R.actualizar_ema(ema, red); Ls += float(lo.detach()) * len(qb)
        lv, pv = TM.bce_val(ema, X, fv, Yt, C.T); av = TM.auc(y[fv], pv); aud = C.auditar(ema, X, fv, y[fv])
        if not np.isfinite(lv): log('ABORTA_NAN bce_val'); sys.exit(3)
        hist.append({'ep': ep + 1, 'loss_tr': Ls / nv, 'bce_val': lv, 'auc_val': av, 's': round(time.time() - te, 1), **aud})
        if lv < mejor: mejor, est, em = lv, {k: v.clone() for k, v in ema.state_dict().items()}, ep + 1
        torch.save({'id': IDE, 'red': red.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'e': (mejor, est, em, hist, ep + 1)}, CK + '.tmp'); os.replace(CK + '.tmp', CK)
        log(f'ep {ep+1:2d} loss {Ls/nv:.5f} bce {lv:.5f} auc {av:.4f} | mejor {em} | {time.time()-te:.0f}s |', ' '.join(f'{k} {v:.4f}' for k, v in aud.items()))
    torch.save(est, D + '/pesos.pt.tmp'); os.replace(D + '/pesos.pt.tmp', D + '/pesos.pt'); h = hashlib.sha256(open(D + '/pesos.pt', 'rb').read()).hexdigest()
    K.guardar(D + '/FIN.json', IDE | {'parametros': sum(p.numel() for p in red.parameters()), 'epocas': len(hist), 'mejor_epoca': em, 'bce_val_mejor': mejor, 'auc_val_mejor': hist[em - 1]['auc_val'], 'historial': hist, 'segundos': round(time.time() - t0, 1), 'hilos': HILOS, 'sha256_pesos': h})
    log('FIN', brazo, sem, 'epocas', len(hist), 'mejor', em, 'auc_val', round(hist[em - 1]['auc_val'], 4))
