"""Prueba sintetica de CS y CS-R. Uso: python -B -X utf8 sintetico_cs.py <CS|CS-R> <semilla> [pasos_humo]
Mismo generador, receta y metricas que TS-LIF-CTX (ext_ctx/sintetico_ctx.py, importados sin cambios), con datos y semillas NUEVOS:
256 000 ejemplos (100001), validacion 10 000 (100002), evaluacion 30 000 (100003); lote 64, 4 000 pasos, AdamW 1e-3, recorte 0,5, EMA 0,995, eleccion por BCE de validacion cada 200 pasos. La evaluacion se abre una vez, al terminar."""
import sys, os, json, time, copy, hashlib
sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, torch, torch.nn.functional as F
import red_cs as N, sintetico_ctx as S, comun_cs as K
G, R, OUT = S.G, S.R, 'C:/tscmp/out/ext_cs_sintetico'; COD = ('C:/tscmp/ext_cs/red_cs.py', 'C:/tscmp/ext_cs/sintetico_cs.py', 'C:/tscmp/ext_cs/comun_cs.py', 'C:/tscmp/ext_n1/red_n1.py', 'C:/tscmp/ext_ctx/red_ctx.py', 'C:/tscmp/ext_ctx/generador_ctx.py', 'C:/tscmp/ext_ctx/sintetico_ctx.py')
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
def sin_wd(k, p): return p.ndim < 2 or k == 'rpb' or k.startswith(('wq.', 'wk.'))


def extra(red, X, y, reg, J):
    """AUC de z0 solo en P y localizacion estricta (deciden); el resto es descriptivo."""
    red.eval(); lote = range(0, len(X), 1000)
    with torch.no_grad(): o = [red(X[j:j+1000], audit=True) for j in lote]; zu = torch.cat([red(X[j:j+1000], pesos='uniformes') for j in lote]).numpy()
    z0 = torch.cat([u['z0'] for u in o]).numpy(); C = torch.cat([u['contributions'] for u in o]).abs().numpy(); P, H = reg == 0, reg == 1; red.train()
    m = {'auc_P_z0': S.auc(y[P], z0[P]), 'pos_aporte_estricto': float(((C[H].argmax(1) == J[H]) & (C[H].max(1) > 0)).mean()), 'auc_pesos_uniformes': S.auc(y, zu), 'auc_H_pesos_uniformes': S.auc(y[H], zu[H])}
    for k in ('P1', 'P2'): t = torch.stack([u['tasas'][k] for u in o]).mean(0); m |= {f'tasa_{k}': float(t.mean()), f'mudas_{k}': int((t < .01).sum()), f'saturadas_{k}': int((t > .99).sum())}
    return m


if __name__ == '__main__':
    brazo, sem = sys.argv[1], int(sys.argv[2]); humo = int(sys.argv[3]) if len(sys.argv) > 3 else 0; assert brazo in ('CS', 'CS-R'); torch.set_num_threads(4)
    if not humo:
        import sellar_cs as SE
        if not SE.verificar(): print('ABORTA_SELLO'); sys.exit(4)
    D = OUT + ('_humo' if humo else ''); os.makedirs(D, exist_ok=True); f_out = f'{D}/{brazo}_s{sem}.json'
    if os.path.exists(f_out): print('ya hecho', f_out); sys.exit(0)
    s0 = (99001, 99002, 99003) if humo else (100001, 100002, 100003); n = (max(64*humo, 2048), 2000, 3000) if humo else (256_000, 10_000, 30_000); t0 = time.time()
    Xt, yt, *_ = G.generar(n[0], s0[0]); Xv, yv, *_ = G.generar(n[1], s0[1]); q9 = np.quantile(Xt[:, -1].astype(np.float64), np.linspace(.01, .99, 9), axis=0, method='linear').T.astype(np.float32); Xt, Xv, Yt, Yv = map(torch.from_numpy, (Xt, Xv, yt, yv))
    torch.manual_seed(sem); red = N.hacer(brazo, q9); red.calibrar(Xt[:2048, -1]); ema = copy.deepcopy(red); P = list(red.named_parameters())
    opt = torch.optim.AdamW([{'params': [p for k, p in P if sin_wd(k, p)], 'weight_decay': 0.}, {'params': [p for k, p in P if not sin_wd(k, p)], 'weight_decay': .01}], lr=1e-3)
    orden = np.random.default_rng(sem + 11).permutation(n[0]); mejor, est, hist = 1e9, None, []; pasos = humo or n[0]//64; cada = 200 if not humo else max(1, humo//2)
    for k in range(pasos):
        ib = orden[k*64:(k+1)*64]; opt.zero_grad(); L = N.perdida_cs(red, Xt[ib], Yt[ib])
        if not torch.isfinite(L): print('ABORTA_NAN'); sys.exit(3)
        L.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), .5); opt.step(); R.actualizar_ema(ema, red)
        if (k+1) % cada == 0:
            zv = S.evalua(ema, Xv); b = float(F.binary_cross_entropy_with_logits(zv, Yv)); hist.append((k+1, float(L.detach()), b, S.auc(yv, zv.numpy()))); print(brazo, sem, k+1, '%.4f %.4f %.4f' % hist[-1][1:], '%.0fs' % (time.time()-t0), flush=True)
            if not np.isfinite(b): print('ABORTA_NAN bce de validacion'); sys.exit(3)
            if b < mejor: mejor, est = b, copy.deepcopy(ema.state_dict())
    ema.load_state_dict(est); Xe, ye, reg, J, lat = G.generar(n[2], s0[2]); XE = torch.from_numpy(Xe); m = S.metricas(ema, {'CS': 'CTX', 'CS-R': 'CTX-R'}[brazo], XE, ye, reg, J, lat); x = extra(ema, XE, ye, reg, J)      # nombres de rama de `metricas`
    if not all(np.isfinite(np.asarray(v, float)).all() for v in (*m.values(), *x.values()) if v is not None): print('ABORTA_NAN metricas'); sys.exit(3)
    fp = f'{D}/{brazo}_s{sem}_pesos.pt'; torch.save(est, fp + '.tmp'); os.replace(fp + '.tmp', fp)
    K.guardar(f_out, {'manifiesto': K.manifiesto(), 'brazo': brazo, 'semilla': sem, 'parametros': sum(p.numel() for p in red.parameters()), 'metricas': m, 'extra': x, 'historial': hist, 'segundos': round(time.time()-t0, 1), 'sha_pesos': sha(f'{D}/{brazo}_s{sem}_pesos.pt'), 'sha_codigo': {f: sha(f) for f in COD}}); print('FIN', brazo, sem, json.dumps(m), json.dumps(x))
