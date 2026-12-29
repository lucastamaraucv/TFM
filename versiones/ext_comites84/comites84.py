"""Comité de RG menos comité de GRU2eg en los 84 días (00_regla.md). Se ejecuta una vez, después de EVALUACION_ETAPA2.json. Uso: comites84.py real | ensayo (etiquetas inventadas y 300 filas por día)"""
import sys, os, json, time; sys.path[:0] = ['C:/tscmp/ext_rg_tiempo']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
import evaluar_tiempo as V, sellar_tiempo as SL, numpy as np, torch
O, AQUI = V.O, 'C:/tscmp/ext_comites84'
if __name__ == '__main__':
    assert sys.argv[1:] in (['real'], ['ensayo']); EN = sys.argv[1] == 'ensayo'; SAL = AQUI + ('/ENSAYO.json' if EN else '/RESULTADO.json'); assert EN or not os.path.exists(SAL), 'ya evaluado'; torch.set_num_threads(int(os.environ.get('HILOS', 8))); t0 = time.time(); a, G = {}, {}; pr = lambda z: 1/(1 + np.exp(-z.astype(np.float64)))
    E1 = json.load(open(O + '/EVALUACION_TIEMPO.json', encoding='utf-8')); E2 = None if EN else json.load(open(O + '/EVALUACION_ETAPA2.json', encoding='utf-8')); mani = SL.verificar()
    for c in V.CO:
        D = V.datos(c); f = D.fm; z = np.load(f'{O}/pred_{c}.npz'); assert np.array_equal(z['f'], f); y = D.Y[f].astype(np.float64); i = np.arange(len(f)); P = {}
        if EN: r = np.random.default_rng(1); i = np.sort(np.concatenate([r.choice(np.where(D.dd[f] == k)[0], 300, replace=False) for k in np.unique(D.dd[f])])); y = r.integers(0, 2, len(f)).astype(np.float64)
        y, g = y[i], f[i]; dias = np.unique(D.dd[g]); dp = np.searchsorted(dias, D.dd[g]); assert len(dias) == V.ND
        for n in ('RG', 'RG-Sp', 'RG-S'):
            P[n, 'comite'] = np.mean([pr(z[f'{n}_s{s}'][i]) for s in V.SEM], 0); a[c, n] = V.auc2(y, P[n, 'comite'])
            if not EN: assert abs(a[c, n] - E1['auc_ensamble'][n][c]) < 1e-6, (c, n)
        q = {}
        for s in V.SEM:
            red = V.RM.CATALOGO['GRU2eg'](D.q9); assert getattr(red, 'ne1', 10) == 21; D.ne1 = 21; b = f'{O}/{c}_GRU2eg_s{s}'
            if not EN:
                j, k = json.load(open(b + '.json')), json.load(open(b + '.corte.json')); assert j['sha_pesos'] == k['sha_pesos'] == V.sha(b + '.pt') and (k['corte'], k['red'], k['semilla'], k['manifiesto']) == (c, 'GRU2eg', s, mani); red.load_state_dict(torch.load(b + '.pt'), strict=True)
            q[s] = V.T.predecir(red, D, g)['z'].astype(np.float64); assert np.isfinite(q[s]).all()
            if not EN: assert abs(V.auc2(y, q[s]) - E2['auc'][f'{c}_GRU2eg_{s}']) < 1e-6, (c, s)
        P['GRU2eg', 'comite'] = np.mean([pr(q[s]) for s in V.SEM], 0); a[c, 'GRU2eg'] = V.auc2(y, P['GRU2eg', 'comite']); G[c] = V.boot(P, y, dp, V.ND, 2, V.B, V.SB[c]); assert all(np.isfinite(v).all() for v in G[c].values())
        if not EN: np.savez_compressed(f'{AQUI}/pred_gru_{c}.npz', f=g, **{f'GRU2eg_s{s}': q[s].astype(np.float32) for s in V.SEM})
        print(time.strftime('%H:%M:%S'), c, 'listo', round(time.time() - t0), 's', flush=True)
    K = {}
    for n in ('GRU2eg', 'RG-Sp', 'RG-S'):
        g = [G[c]['RG', 'comite'] - G[c][n, 'comite'] for c in V.CO]; d = [a[c, 'RG'] - a[c, n] for c in V.CO]; ic = [float(v) for v in np.percentile(np.mean(g, 0), (2.5, 97.5))]
        K[f'comité RG - comité {n}'] = {'media': float(np.mean(d)), 'ic95': ic, 'por_corte': dict(zip(V.CO, map(float, d))), 'ic95_por_corte': {c: [float(v) for v in np.percentile(x, (2.5, 97.5))] for c, x in zip(V.CO, g)}}
    p = K['comité RG - comité GRU2eg']; p['lectura'] = 'supera RG' if p['ic95'][0] > 0 and min(p['por_corte'].values()) > 0 else 'supera GRU' if p['ic95'][1] < 0 else 'sin conclusión'; p['llega_a_0,001'] = p['media'] >= .001
    R = {'contrastes': K, 'auc_comite': {n: {c: a[c, n] for c in V.CO} | {'media': float(np.mean([a[c, n] for c in V.CO]))} for n in ('RG', 'GRU2eg', 'RG-Sp', 'RG-S')}, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}
    json.dump(R, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print('ENSAYO_OK' if EN else json.dumps(R, indent=1, ensure_ascii=False), round((time.time() - t0)/60, 1), 'min')
