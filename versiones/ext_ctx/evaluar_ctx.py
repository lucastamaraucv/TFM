"""Evaluacion de TS-LIF-CTX (protocolo 00_protocolo_ctx.md). Uso: evaluar_ctx.py cribado   (2 semillas, 119 386 filas, reglas de avance)
     evaluar_ctx.py final     (5 semillas, 200 000 filas de R43, 4 contrastes, bootstrap circular de 2 dias x 14 bloques, 10 000 replicas, semilla 20268801). Cada modo se ejecuta UNA vez."""
import sys, os, json, hashlib
sys.path[:0] = ['C:/tscmp/ext_ctx']
import entrenar_ctx as C, numpy as np, torch, tia1s_modelo as TM, entrenar_r77 as E, evaluar_r43 as V43, variantes_r43 as V, comparadores as CP, sellar_ctx as SE, preparar_ctx as PC
Q = 'C:/tscmp/ext_ctx/cuantiles_ctx.npy'; RUTA = lambda m, s: {'A1': f'C:/tscmp/out/ext_r43/A1_s{s}', 'LSTM48': f'C:/tscmp/out/todos_comparadores/LSTM_s{s}'}.get(m, f'{C.OUT}/{m}_s{s}')
hacer = lambda m: V.hacer_red('A1') if m == 'A1' else CP.hacer_comparador('LSTM') if m == 'LSTM48' else C.hacer(m, np.load(Q))

if __name__ == '__main__':
    modo = sys.argv[1]; assert modo in ('cribado', 'final'); torch.set_num_threads(C.HILOS); SAL = f'{C.OUT}/EVALUACION_{modo}.json'; assert not os.path.exists(SAL), 'ya evaluado'
    if not SE.verificar(): sys.exit('SELLO ROTO')
    sem = C.SEMS[:2] if modo == 'cribado' else C.SEMS; MOD = ('CTX', 'CTX-R', 'LSTM36-P', 'LSTM48-EMA', 'A1', 'LSTM48'); falt = [RUTA(m, s) for m in MOD for s in sem if not os.path.exists(RUTA(m, s) + '/FIN.json')]
    if falt: sys.exit(f'FALTAN {falt}')
    X, S, nom, cand, dd, tr, va = E.cargar(); e = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True)
    f = np.load('C:/tscmp/ext_ctx/indices_cribado_ctx.npy' if modo == 'cribado' else 'C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); y = S['Y'][f].astype(np.float64); f_va = np.flatnonzero(cand & np.isin(dd, va))
    assert np.isin(f, f_va).all() and len(f) == len(np.unique(f)) == (119386 if modo == 'cribado' else 200000) and len(np.unique(dd[f])) == 28 and np.intersect1d(f, np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy')).size == 0
    if modo == 'cribado': assert np.array_equal(f, PC.indices(cand, dd, va))
    pr, a, bc, h, aud = {}, {}, {}, {}, {}
    for m in MOD:
        for s in sem:
            r = hacer(m); rp = RUTA(m, s) + '/pesos.pt'; h[f'{m}_s{s}'] = hashlib.sha256(open(rp, 'rb').read()).hexdigest(); fin = json.load(open(RUTA(m, s) + '/FIN.json', encoding='utf-8')); assert m in ('A1', 'LSTM48') or (fin['sha256_pesos'], fin['brazo'], fin['semilla']) == (h[f'{m}_s{s}'], m, s)
            r.load_state_dict(torch.load(rp, map_location='cpu'), strict=True); p = TM.predecir(r, X, f, C.T); assert np.isfinite(p).all(); pr[m, s] = p; a[m, s] = TM.auc(y, p); bc[m, s] = V43.bce(y, p); aud[f'{m}_s{s}'] = C.auditar(r, X, f, y); print(m, s, round(a[m, s], 5), aud[f'{m}_s{s}'], flush=True)
    D = lambda m, n, ss=sem: [a[m, s] - a[n, s] for s in ss]; R = {'modo': modo, 'filas': len(f), 'auc': {f'{m}_s{s}': v for (m, s), v in a.items()}, 'auc_media': {m: float(np.mean([a[m, s] for s in sem])) for m in MOD}, 'bce': {f'{m}_s{s}': v for (m, s), v in bc.items()}, 'auditoria': aud, 'sha256_pesos': h}
    if modo == 'cribado':
        k = {f'media CTX-{n} >= {u}': float(np.mean(D('CTX', n))) >= u for n, u in (('A1', .0015), ('LSTM48', -.0012), ('CTX-R', -.0003), ('LSTM36-P', -.0015))} | {'CTX-A1 positiva en ambas': min(D('CTX', 'A1')) > 0}
        k |= {'std lambda >= 0,03 en ambas': min(aud[f'CTX_s{s}']['std_lambda'] for s in sem) >= .03, 'rms delta >= 0,03 en ambas': min(aud[f'CTX_s{s}']['rms_delta'] for s in sem) >= .03}; R |= {'reglas': k, 'AMPLIA_A_5_SEMILLAS': all(k.values())}
    else:
        dias = np.unique(dd[f]); dp = np.searchsorted(dias, dd[f]); pp = {k: TM.preparar_auc(v.astype(np.float64), y) for k, v in pr.items() if k[0] != 'LSTM48-EMA'}; B = V43.boot(pp, dp, len(dias), 2, 10_000, 20268801); assert all(np.isfinite(v).all() for v in B.values()), 'bootstrap no finito'; R['contrastes'] = {}
        for n in ('A1', 'LSTM48', 'CTX-R', 'LSTM36-P'):
            d = np.mean([B['CTX', s] - B[n, s] for s in sem], 0); pc = lambda *q: [float(v) for v in np.percentile(d, q)]; R['contrastes'][n] = {'media': float(np.mean(D('CTX', n))), 'por_semilla': D('CTX', n), 'favorables': int(sum(x > 0 for x in D('CTX', n))), 'ic95': pc(2.5, 97.5), 'ic98_75_familia': pc(.625, 99.375), 'media_3_semillas_nuevas': float(np.mean(D('CTX', n, sem[2:])))}
        c = R['contrastes']; ok = lambda n, u: c[n]['media'] >= u and c[n]['favorables'] >= 4 and c[n]['ic98_75_familia'][0] > 0; L = c['LSTM48']
        R['afirmaciones'] = {'mejora relevante sobre A1': ok('A1', .001), 'alcanza 0,85425': R['auc_media']['CTX'] >= .85425, 'alcanza practicamente al LSTM': L['media'] >= -.0005, 'no inferior al LSTM': L['ic98_75_familia'][0] > -.0005, 'supera descriptivamente al LSTM': L['media'] > 0, 'superioridad respaldada': L['media'] > 0 and L['ic98_75_familia'][0] > 0, 'atencion dinamica relevante': ok('CTX-R', .0005)}
    json.dump(R, open(SAL, 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps({k: R[k] for k in R if k in ('auc_media', 'reglas', 'AMPLIA_A_5_SEMILLAS', 'contrastes', 'afirmaciones')}, indent=1, ensure_ascii=False))
