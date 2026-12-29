"""Etapa 2 de 00_protocolo_tiempo.md (descriptiva, sin umbral): RG menos GRU2eg, regresión logística y ExtraTrees en las filas de evaluación de los tres cortes. Usa las predicciones ya guardadas de la etapa 1.
Uso: evaluar_etapa2.py real | ensayo   (el ensayo usa etiquetas y predicciones inventadas)"""
import sys, os, json, time; sys.path[:0] = ['C:/tscmp/ext_rg_tiempo']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
import evaluar_tiempo as V, sellar_tiempo as SL, numpy as np, torch
O, CO, SEM = V.O, V.CO, V.SEM; MOD = ('GRU2eg', 'LOG', 'ET')
if __name__ == '__main__':
    assert sys.argv[1:] in (['real'], ['ensayo']); EN = sys.argv[1] == 'ensayo'; SAL = O + ('/ENSAYO_2.json' if EN else '/EVALUACION_ETAPA2.json'); assert EN or not os.path.exists(SAL), 'ya evaluado'; torch.set_num_threads(int(os.environ.get('HILOS', 12))); t0 = time.time(); a, G, au = {}, {}, {}
    if not EN:
        mani = SL.verificar(); assert os.path.exists(O + '/EVALUACION_TIEMPO.json'), 'primero la etapa 1'
        for c in CO:
            for s in SEM: b = f'{O}/{c}_GRU2eg_s{s}'; j, k = json.load(open(b + '.json')), json.load(open(b + '.corte.json')); assert (j['red'], j['semilla'], j['epocas'], j['parametros'], j['seg'], j['fino'], j['sha_pesos']) == ('GRU2eg', s, 60, 38121, 'X21.npy', 'fino2.npy', SL.sha(b + '.pt')) and (k['corte'], k['red'], k['semilla'], k['manifiesto'], k['sha_pesos']) == (c, 'GRU2eg', s, mani, j['sha_pesos']), b
            for n in ('LOG', 'ET'): j = json.load(open(f'{O}/tab_{c}_{n}.json')); assert (j['corte'], j['modelo'], j['manifiesto'], j['sha_predicciones']) == (c, n, mani, SL.sha(f'{O}/tab_{c}_{n}.npz'))
    for c in CO:
        D = V.datos(c); f = D.fm; y = D.Y[f].astype(np.float64); dias = np.unique(D.dd[f]); dp = np.searchsorted(dias, D.dd[f]); P = {}
        if EN: r = np.random.default_rng(3); y = r.integers(0, 2, len(f)).astype(np.float64); P = {k: r.normal(size=len(f)) for k in [('RG', s) for s in SEM] + [('GRU2eg', s) for s in SEM] + [('LOG', 0), ('ET', 0)]}
        else:
            z = np.load(f'{O}/pred_{c}.npz'); assert np.array_equal(z['f'], f); e1 = json.load(open(O + '/EVALUACION_TIEMPO.json', encoding='utf-8'))['auc']
            for s in SEM: P['RG', s] = z[f'RG_s{s}'].astype(np.float64); assert abs(V.auc2(y, P['RG', s]) - e1[f'{c}_RG_s{s}']) < 1e-6
            for s in SEM: red = V.RM.CATALOGO['GRU2eg'](D.q9); D.ne1 = getattr(red, 'ne1', 10); assert D.ne1 == 21; red.load_state_dict(torch.load(f'{O}/{c}_GRU2eg_s{s}.pt'), strict=True); P['GRU2eg', s] = V.T.predecir(red, D, f)['z'].astype(np.float64)
            for n in ('LOG', 'ET'): w = np.load(f'{O}/tab_{c}_{n}.npz'); assert np.array_equal(w['f'], f); P[n, 0] = w['p'].astype(np.float64)
        for k, p in P.items(): a[(c, *k)] = V.auc2(y, p)
        G[c] = V.boot(P, y, dp, V.ND, 2, V.B, V.SB[c]); assert all(np.isfinite(v).all() for v in G[c].values()); print(time.strftime('%H:%M:%S'), c, 'listo', round(time.time() - t0), 's', flush=True)
    m = lambda d, n: np.mean([d[k] for k in d if k[0] == n], 0); A = {n: {c: float(np.mean([a[c, n, s] for s in (SEM if n in ('RG', 'GRU2eg') else (0,))])) for c in CO} for n in ('RG', *MOD)}; K = {}
    for n in MOD: g = {c: m(G[c], 'RG') - m(G[c], n) for c in CO}; K[f'RG - {n}'] = {'media': float(np.mean([A['RG'][c] - A[n][c] for c in CO])), 'ic95': [float(v) for v in np.percentile(np.mean(list(g.values()), 0), (2.5, 97.5))], 'por_corte': {c: A['RG'][c] - A[n][c] for c in CO}, 'ic95_por_corte': {c: [float(v) for v in np.percentile(g[c], (2.5, 97.5))] for c in CO}} | ({'por_semilla': [float(np.mean([a[c, 'RG', s] - a[c, n, s] for c in CO])) for s in SEM]} if n == 'GRU2eg' else {})
    R = {'contrastes': K, 'auc_media': {n: v | {'media': float(np.mean(list(v.values())))} for n, v in A.items()}, 'auc': {'_'.join(map(str, k)): v for k, v in a.items()}, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}; json.dump(R, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print('ENSAYO_OK' if EN else json.dumps({k: R[k] for k in ('contrastes', 'auc_media')}, indent=1), round((time.time() - t0)/60, 1), 'min')
