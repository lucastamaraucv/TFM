"""Prueba sintetica de N1. Uso: python -B -X utf8 sintetico_n1.py <semilla> [pasos_humo]
Mismo generador, receta y metricas que TS-LIF-CTX (`ext_ctx/sintetico_ctx.py`, funcion `metricas` importada sin cambios), con datos y semillas NUEVOS:
256 000 ejemplos (94001), validacion 10 000 (94002), evaluacion 30 000 (94003); lote 64, 4 000 pasos, AdamW 1e-3, recorte 0,5, EMA 0,995, eleccion por BCE de validacion cada 200 pasos.
La evaluacion se abre una vez, al terminar, con el estado elegido en validacion."""
import sys, os, json, time, copy, hashlib
sys.path[:0] = ['C:/tscmp/ext_n1', 'C:/tscmp/ext_ctx']
import numpy as np, torch, torch.nn.functional as F
import red_n1 as N, sintetico_ctx as S
G, R, OUT, COD = S.G, S.R, 'C:/tscmp/out/ext_n1', ('C:/tscmp/ext_n1/red_n1.py', 'C:/tscmp/ext_n1/sintetico_n1.py', 'C:/tscmp/ext_ctx/generador_ctx.py', 'C:/tscmp/ext_ctx/sintetico_ctx.py', 'C:/tscmp/ext_ctx/red_ctx.py')
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()


def extra(red, X, y, reg, J):
    """Descriptivos sin decision: intervenciones sobre los pesos, compuertas y tasas."""
    red.eval(); g = torch.Generator().manual_seed(94005); perm = lambda A: torch.gather(A, 2, torch.rand(len(A), 1, 31, generator=g).argsort(-1).expand_as(A)); unif = lambda A: torch.full_like(A, 1/31); m = {}
    with torch.no_grad():
        for n, f in (('uniformes', unif), ('permutados', perm)): z = torch.cat([red(X[j:j+1000], interv=f) for j in range(0, len(X), 1000)]).numpy(); m |= {f'auc_{n}': S.auc(y, z), f'auc_H_{n}': S.auc(y[reg == 1], z[reg == 1])}
        o = [red(X[j:j+1000], audit=True) for j in range(0, len(X), 1000)]
    ab = torch.cat([u['gates'].mean(-1) for u in o]).numpy(); C = torch.cat([u['contributions'] for u in o]).abs().numpy(); h = reg == 1
    m |= {'pos_aporte_estricto': float(((C[h].argmax(1) == J[h]) & (C[h].max(1) > 0)).mean()), 'sin_senal': float((torch.cat([u['senal'] for u in o]) < 1e-8).float().mean())}      # un ejemplo sin aporte cuenta como fallo de localizacion
    m |= {f'apertura_simple_{n}': [float(v) for v in ab[reg == k].mean(0)] for k, n in enumerate('PHN')}
    for k in o[0]['tasas']: r = torch.stack([u['tasas'][k] for u in o]).mean(0); m[f'tasa_{k}'] = float(r.mean()); m[f'muertos_{k}'] = int((r < .01).sum()); m[f'saturados_{k}'] = int((r > .99).sum())
    red.train(); return m


if __name__ == '__main__':
    sem = int(sys.argv[1]); humo = int(sys.argv[2]) if len(sys.argv) > 2 else 0; torch.set_num_threads(4)
    if not humo:
        import sellar_n1 as SE
        if not SE.verificar(): print('ABORTA_SELLO'); sys.exit(4)
    D = OUT + ('_humo' if humo else ''); os.makedirs(D, exist_ok=True); f_out = f'{D}/N1_s{sem}.json'
    if os.path.exists(f_out): print('ya hecho', f_out); sys.exit(0)
    s0 = (99001, 99002, 99003) if humo else (94001, 94002, 94003); n = (max(64*humo, 2048), 2000, 3000) if humo else (256_000, 10_000, 30_000); t0 = time.time()
    Xt, yt, *_ = G.generar(n[0], s0[0]); Xv, yv, *_ = G.generar(n[1], s0[1]); q9 = np.quantile(Xt[:, -1].astype(np.float64), np.linspace(.01, .99, 9), axis=0, method='linear').T.astype(np.float32); Xt, Xv, Yt, Yv = map(torch.from_numpy, (Xt, Xv, yt, yv))
    torch.manual_seed(sem); red = N.RedN1(q9); red.calibrar(Xt[:2048]); ema = copy.deepcopy(red); P = list(red.named_parameters()); sin_wd = lambda k, p: p.ndim < 2 or k == 'rpb' or k.startswith('wb.')
    opt = torch.optim.AdamW([{'params': [p for k, p in P if sin_wd(k, p)], 'weight_decay': 0.}, {'params': [p for k, p in P if not sin_wd(k, p)], 'weight_decay': .01}], lr=1e-3)
    orden = np.random.default_rng(sem + 11).permutation(n[0]); mejor, est, hist = 1e9, None, []; pasos = humo or n[0]//64; cada = 200 if not humo else max(1, humo//2)
    for k in range(pasos):
        ib = orden[k*64:(k+1)*64]; opt.zero_grad(); L = N.perdida_n1(red, Xt[ib], Yt[ib])
        if not torch.isfinite(L): print('ABORTA_NAN'); sys.exit(3)
        L.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), .5); opt.step(); red.proyectar(); R.actualizar_ema(ema, red)
        if (k+1) % cada == 0:
            zv = S.evalua(ema, Xv); b = float(F.binary_cross_entropy_with_logits(zv, Yv)); hist.append((k+1, float(L.detach()), b, S.auc(yv, zv.numpy()))); print('N1', sem, k+1, '%.4f %.4f %.4f' % hist[-1][1:], '%.0fs' % (time.time()-t0), flush=True)
            if not np.isfinite(b): print('ABORTA_NAN bce de validacion'); sys.exit(3)
            if b < mejor: mejor, est = b, copy.deepcopy(ema.state_dict())
    ema.load_state_dict(est); Xe, ye, reg, J, lat = G.generar(n[2], s0[2]); XE = torch.from_numpy(Xe); m = S.metricas(ema, 'CTX', XE, ye, reg, J, lat); x = extra(ema, XE, ye, reg, J)      # 'CTX' = rama de metricas con apertura y aportes
    if not all(np.isfinite(np.asarray(v, float)).all() for v in (*m.values(), *x.values()) if v is not None): print('ABORTA_NAN metricas'); sys.exit(3)
    torch.save(est, f'{D}/N1_s{sem}_pesos.pt')
    json.dump({'brazo': 'N1', 'semilla': sem, 'parametros': sum(p.numel() for p in red.parameters()), 'metricas': m, 'descriptivos': x, 'historial': hist, 'segundos': round(time.time()-t0, 1), 'sha_pesos': sha(f'{D}/N1_s{sem}_pesos.pt'), 'sha_codigo': {f: sha(f) for f in COD}}, open(f_out, 'w'), indent=1); print('FIN N1', sem, json.dumps(m), json.dumps(x))
