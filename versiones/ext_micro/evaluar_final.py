"""Evaluacion final UNICA de la campana micro (protocolo §5 + enmiendas). Lee CONGELADO.json (redes, semillas, etiqueta y huellas del codigo), comprueba que estan TODAS las corridas y solo entonces puntua las 200 000 filas de R43.
Bootstrap circular de 2 dias (14 bloques, 28 dias), 10 000 replicas, semilla 20270323. Intervalos del 95 % y del 98,75 %; las reglas usan el de 98,75 %."""
import os, sys, json, hashlib, time; os.environ['FILAS'] = 'filas_fin.npz'; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import numpy as np, torch
import entrenar_micro as T, red_micro as RM, tia1s_modelo as TM
from evaluar_cs import boot
O, SAL = T.O, T.O + '/EVALUACION_FINAL.json'; sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()

if __name__ == '__main__':
    assert not os.path.exists(SAL), 'ya evaluado'; torch.set_num_threads(8); C = json.load(open('C:/tscmp/ext_micro/CONGELADO.json', encoding='utf-8')); mal = [f for f, h in C['huellas'].items() if sha('C:/tscmp/ext_micro/' + f) != h]; assert not mal, mal
    R, S, et = C['redes'], C['semillas'], C['etiqueta']; assert S == [101, 102, 103] and set(R) == {'red', 'gemela', 'gru', 'gru2', 'cs'} and len(set(R.values())) == 5 and os.environ.get('SEG') is None and os.environ.get('FINO') is None; mal = [k for k, h in C['datos'].items() if sha(T.P + '/' + k) != h]; assert not mal, mal
    B = lambda n, s: f'{O}/{et}_{n}_s{s}'; falta = [(n, s) for n in R.values() for s in S if not (os.path.exists(B(n, s) + '.pt') and os.path.exists(B(n, s) + '.json'))]; assert not falta, falta
    for n in R.values():
        for s in S: j = json.load(open(B(n, s) + '.json')); assert (j['red'], j['epocas'], j['lr'], j['filas'], j['semilla'], j['seg'], j['fino'], j['sha_pesos']) == (n, C['epocas'], C['lr'], 'filas_fin.npz', s, 'X21.npy', 'fino2.npy', sha(B(n, s) + '.pt')), (n, s, j)
    D = T.Datos()
    for n in R.values():                                                                # carga estricta de las 15 corridas antes de la primera AUC
        for s in S: RM.CATALOGO[n](D.q9).load_state_dict(torch.load(B(n, s) + '.pt'), strict=True)
    f = D.fm; assert np.intersect1d(D.fp, f).size == 0 and len(f) == 200_000 and np.array_equal(f, np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy')); nd = lambda g: [str(D.nom[d]) for d in np.unique(D.dd[g])]; assert max(nd(D.ft)) <= '2023-12-10' and min(nd(f)) >= '2023-12-12' and max(nd(f)) <= '2024-01-13'
    y = D.Y[f].astype(np.float64); dias = np.unique(D.dd[f]); dp = np.searchsorted(dias, D.dd[f]); assert len(dias) == 28; P, aud, a, h = {}, {}, {}, {}; t0 = time.time()
    for r, n in R.items():
        for s in S:
            red = RM.CATALOGO[n](D.q9); D.ne1 = getattr(red, 'ne1', 10); red.load_state_dict(torch.load(B(n, s) + '.pt'), strict=True); h[f'{n}_s{s}'] = sha(B(n, s) + '.pt'); o = T.predecir(red, D, f, ('z', 'z0', 'delta', 'delta_f', 'lambda', 'lambda_f')); P[r, s] = o['z'].astype(np.float64); assert np.isfinite(P[r, s]).all(); a[r, s] = float(TM.auc(y, P[r, s])); aud[f'{r}_s{s}'] = {'bce': T.bce(P[r, s], y)} | ({'auc_z0': float(TM.auc(y, o['z0']))} if 'z0' in o else {}) | {'std_' + k: float(v.std()) for k, v in o.items()}; print(r, n, s, round(a[r, s], 5), round(time.time() - t0), 's', flush=True)
        P['ens ' + r, 0] = np.mean([P[r, s] for s in S], 0); a['ens ' + r, 0] = float(TM.auc(y, P['ens ' + r, 0]))
    G = boot(P, y, dp, 28, 2, 10_000, 20270323); q = lambda d, *p: [float(v) for v in np.percentile(d, p)]
    def par(m, n): d = [a[m, s] - a[n, s] for s in S]; g = np.mean([G[m, s] - G[n, s] for s in S], 0); return {'media': float(np.mean(d)), 'por_semilla': d, 'favorables': sum(x > 0 for x in d), 'ic95': q(g, 2.5, 97.5), 'ic98_75': q(g, .625, 99.375), 'ensamble': a['ens ' + m, 0] - a['ens ' + n, 0], 'ensamble_ic98_75': q(G['ens ' + m, 0] - G['ens ' + n, 0], .625, 99.375)}
    K = {}
    for n, u in (('cs', .003), ('gru', .001), ('gemela', .0005)): c = par('red', n); K[n] = c | {'umbral': u, 'cumple': bool(c['media'] >= u and c['favorables'] == len(S) and c['ic98_75'][0] > 0)}
    ex = {f'red-{n}': par('red', n) for n in R if n not in ('red', 'cs', 'gru', 'gemela')} | {'gru-cs': par('gru', 'cs')}; ab = np.abs(np.asarray(D.X[f][:, 4])); st = {}
    for c, m in (('libro equilibrado (|obi| < 0,5 en escala de entrenamiento)', ab < .5), ('medio', (ab >= .5) & (ab < 1.2)), ('desequilibrado', ab >= 1.2)): st[c] = {'n': int(m.sum())} | {r: float(np.mean([TM.auc(y[m], P[r, s][m]) for s in S])) for r in R}
    r = {'congelado': C, 'filas': len(f), 'dias': 28, 'auc': {f'{m}_s{s}': v for (m, s), v in a.items()}, 'auc_media': {m: float(np.mean([a[m, s] for s in S])) for m in R}, 'auc_ensamble': {m: a['ens ' + m, 0] for m in R}, 'contrastes': K, 'descriptivos': ex, 'por_desequilibrio': st, 'auditoria': aud, 'sha256_pesos': h, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}
    json.dump(r, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); np.savez_compressed(O + '/EVALUACION_FINAL_pred.npz', f=f, **{f'{m}_s{s}'.replace(' ', '_'): v.astype(np.float32) for (m, s), v in P.items()}); print(json.dumps({k: r[k] for k in ('auc_media', 'auc_ensamble', 'contrastes', 'descriptivos', 'por_desequilibrio')}, indent=1, ensure_ascii=False))
