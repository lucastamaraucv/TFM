"""Evaluación única de 00_reglas_memoria.md. Uso: evaluar_memoria.py real | ensayo   (el ensayo usa etiquetas inventadas, las redes del ensayo y pocas filas)"""
import sys, os, json, time; sys.path[:0] = ['C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
SEM, FRASE = (201, 202, 203), {'A': 'Sin memoria, la atención aporta bastante más. En RG, la memoria ya cubre gran parte de ese trabajo', 'B': 'En ese mes, ni la memoria ni la atención sumaron mucho a lo que ya dice el último instante', 'C': 'El pasado aporta a través de la memoria. La atención por sí sola no lo aprovechó', 'SIN CONCLUSIÓN': 'La prueba no permite decidir'}


def veredicto(at_sin, sem_at, ic_at, ic_dif, mem_sin, ic_mem):
    """at_sin, mem_sin: medias; sem_at: por semilla; ic_*: intervalos del 95 %; ic_dif: atención sin memoria menos atención con memoria."""
    if at_sin >= .002 and min(sem_at) > 0 and ic_dif[0] > 0: return 'A'
    if at_sin < .001 and mem_sin < .001 and ic_at[1] < .002 and ic_mem[1] < .002: return 'B'
    if at_sin < .001 and mem_sin >= .002 and ic_mem[0] > .001: return 'C'
    return 'SIN CONCLUSIÓN'


if __name__ == '__main__':
    assert sys.argv[1:] in (['real'], ['ensayo']); EN = sys.argv[1] == 'ensayo'; OM = 'C:/tscmp/out/ext_memoria' + ('_ensayo' if EN else ''); SAL = OM + ('/ENSAYO.json' if EN else '/EVALUACION_MEMORIA.json'); assert EN or not os.path.exists(SAL), 'ya evaluado'
    import evaluar_tiempo as V, sin_memoria, sellar_memoria as SM, numpy as np, torch; torch.set_num_threads(int(os.environ.get('HILOS', 12))); t0 = time.time(); man = 'ensayo' if EN else SM.verificar(); NUE = ('RG-SM', 'RG-S-SM'); sem = (201,) if EN else SEM; HP = {}
    for n in NUE:                                                                        # las redes tienen que estar completas antes de mirar nada
        for s in sem: b = f'{OM}/c3_{n}_s{s}'; j, k = json.load(open(b + '.json')), json.load(open(b + '.fin.json')); assert (j['red'], j['semilla'], j['epocas'], j['parametros'], j['sha_pesos'], k['manifiesto'], k['ensayo'], k['sha_pesos']) == (n, s, 2 if EN else 60, {'RG-SM': 57819, 'RG-S-SM': 38945}[n], SM.sha(b + '.pt'), man, EN, j['sha_pesos']), b; HP[f'{n}_s{s}'] = j['sha_pesos']
    D = V.datos('c3'); f = D.fm; z = np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); assert np.array_equal(z['f'], f); q = np.arange(len(f)) if not EN else np.sort(np.random.default_rng(1).choice(len(f), 40_000, replace=False)); f = f[q]; y = D.Y[f].astype(np.float64); y = np.random.default_rng(2).integers(0, 2, len(f)).astype(np.float64) if EN else y; dias = np.unique(D.dd[f]); dp = np.searchsorted(dias, D.dd[f]); assert len(dias) == 28; P, a = {}, {}
    e1 = json.load(open('C:/tscmp/out/ext_rg_tiempo/EVALUACION_TIEMPO.json', encoding='utf-8'))['auc']
    for n in ('RG', 'RG-S'):
        for s in sem: P[n, s] = z[f'{n}_s{s}'][q].astype(np.float64); a[n, s] = V.auc2(y, P[n, s]); assert EN or abs(a[n, s] - e1[f'c3_{n}_s{s}']) < 1e-6
    for n in NUE:
        for s in sem: red = V.RM.CATALOGO[n](D.q9); red.load_state_dict(torch.load(f'{OM}/c3_{n}_s{s}.pt'), strict=True); P[n, s] = V.T.predecir(red, D, f)['z'].astype(np.float64); a[n, s] = V.auc2(y, P[n, s]); print(time.strftime('%H:%M:%S'), n, s, 'puntuada', round(time.time() - t0), 's', flush=True)
    G = V.boot(P, y, dp, 28, 2, V.B, V.SB['c3']); assert all(np.isfinite(v).all() for v in G.values()); ic = lambda g: [float(v) for v in np.percentile(g, (2.5, 97.5))]
    PAR = {'atención sin memoria': ('RG-SM', 'RG-S-SM'), 'atención con memoria': ('RG', 'RG-S'), 'memoria sin atención': ('RG-S', 'RG-S-SM'), 'memoria con atención': ('RG', 'RG-SM')}; g = {k: np.mean([G[u, s] - G[v, s] for s in sem], 0) for k, (u, v) in PAR.items()}
    por_dia = lambda u, v: [float(np.mean([V.auc2(y[dp == d], P[u, s][dp == d]) - V.auc2(y[dp == d], P[v, s][dp == d]) for s in sem])) for d in range(28)]
    K = {k: {'media': float(np.mean([a[u, s] - a[v, s] for s in sem])), 'ic95': ic(g[k]), 'por_semilla': [a[u, s] - a[v, s] for s in sem], 'dias_a_favor': int(sum(x > 0 for x in por_dia(u, v)))} for k, (u, v) in PAR.items()}
    dif = {'media': K['atención sin memoria']['media'] - K['atención con memoria']['media'], 'ic95': ic(g['atención sin memoria'] - g['atención con memoria'])}
    ve = veredicto(K['atención sin memoria']['media'], K['atención sin memoria']['por_semilla'], K['atención sin memoria']['ic95'], dif['ic95'], K['memoria sin atención']['media'], K['memoria sin atención']['ic95'])
    R = {'VEREDICTO': ve, 'frase': FRASE[ve], 'contrastes': K, 'atención: sin memoria menos con memoria': dif, 'auc_media': {n: float(np.mean([a[n, s] for s in sem])) for n in ('RG', 'RG-S', *NUE)}, 'auc': {f'{n}_s{s}': v for (n, s), v in a.items()}, 'filas': len(f), 'manifiesto': man, 'sha_pesos': HP, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}
    if not EN: np.savez_compressed(OM + '/pred_memoria.npz', f=f, **{f'{n}_s{s}': P[n, s].astype(np.float32) for n in NUE for s in sem})
    json.dump(R, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print('ENSAYO_OK' if EN else json.dumps(R, indent=1, ensure_ascii=False), round((time.time() - t0)/60, 1), 'min')
