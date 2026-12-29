"""Evaluación única de 00_reglas_dudas.md. Uso: evaluar_dudas.py real | ensayo   (el ensayo usa etiquetas inventadas, las redes del ensayo y pocas filas)"""
import sys, os, json, time; sys.path[:0] = ['C:/tscmp/ext_dudas', 'C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
SEM, MARGEN = (201, 202, 203), .0005
FRASE = {'GANA A LAS DOS': 'Sin memoria, la atención aporta algo propio en ese mes. No lo explican el tamaño ni ver el pasado con pesos fijos', 'GANA SOLO AL CONTROL': 'Lo útil es ver el pasado. Elegir a dónde mirar no mostró la ventaja pedida', 'NO GANA A NINGUNA': 'La mejora de la atención sin memoria no se le puede atribuir a ella', 'SIN CONCLUSIÓN': 'La prueba no permite decidir'}
gana = lambda c: bool(c['media'] >= MARGEN and min(c['por_semilla']) > 0 and c['ic97_5'][0] > 0)


def veredicto(control, fijos):
    a, b = gana(control), gana(fijos); return 'GANA A LAS DOS' if a and b else 'GANA SOLO AL CONTROL' if a else 'SIN CONCLUSIÓN' if b else 'NO GANA A NINGUNA'


if __name__ == '__main__':
    assert sys.argv[1:] in (['real'], ['ensayo']); EN = sys.argv[1] == 'ensayo'; OM = 'C:/tscmp/out/ext_dudas' + ('_ensayo' if EN else ''); SAL = OM + ('/ENSAYO.json' if EN else '/EVALUACION_DUDAS.json'); assert EN or not os.path.exists(SAL), 'ya evaluado'
    import evaluar_tiempo as V, redes_dudas as RD, sellar_dudas as SM, numpy as np, torch; torch.set_num_threads(int(os.environ.get('HILOS', 12))); t0 = time.time(); man = 'ensayo' if EN else SM.verificar(); NUE = tuple(RD.NPAR); sem = (201,) if EN else SEM; HP = {}
    for n in NUE:                                                                        # las redes tienen que estar completas antes de mirar nada
        for s in sem: b = f'{OM}/c3_{n}_s{s}'; j, k = json.load(open(b + '.json')), json.load(open(b + '.fin.json')); assert (j['red'], j['semilla'], j['epocas'], j['parametros'], j['sha_pesos'], k['manifiesto'], k['ensayo'], k['sha_pesos']) == (n, s, 2 if EN else 60, RD.NPAR[n], SM.sha(b + '.pt'), man, EN, j['sha_pesos']), b; HP[f'{n}_s{s}'] = j['sha_pesos']
    D = V.datos('c3'); f = D.fm; z1, z2 = np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'), np.load('C:/tscmp/out/ext_memoria/pred_memoria.npz'); assert np.array_equal(z1['f'], f) and np.array_equal(z2['f'], f); q = np.arange(len(f)) if not EN else np.sort(np.random.default_rng(1).choice(len(f), 40_000, replace=False)); f = f[q]
    y = np.random.default_rng(2).integers(0, 2, len(f)).astype(np.float64) if EN else D.Y[f].astype(np.float64); dias = np.unique(D.dd[f]); dp = np.searchsorted(dias, D.dd[f]); assert len(dias) == 28; P, a = {}, {}
    e1 = {k[3:]: v for k, v in json.load(open('C:/tscmp/out/ext_rg_tiempo/EVALUACION_TIEMPO.json', encoding='utf-8'))['auc'].items() if k.startswith('c3_')} | json.load(open('C:/tscmp/out/ext_memoria/EVALUACION_MEMORIA.json', encoding='utf-8'))['auc']
    for n, z in (('RG', z1), ('RG-S', z1), ('RG-Sp', z1), ('RG-SM', z2), ('RG-S-SM', z2)):
        for s in sem: P[n, s] = z[f'{n}_s{s}'][q].astype(np.float64); a[n, s] = V.auc2(y, P[n, s]); assert EN or abs(a[n, s] - e1[f'{n}_s{s}']) < 1e-6, (n, s)
    for n in NUE:
        for s in sem: red = V.RM.CATALOGO[n](D.q9); red.load_state_dict(torch.load(f'{OM}/c3_{n}_s{s}.pt'), strict=True); P[n, s] = V.T.predecir(red, D, f)['z'].astype(np.float64); a[n, s] = V.auc2(y, P[n, s]); print(time.strftime('%H:%M:%S'), n, s, 'puntuada', round(time.time() - t0), 's', flush=True)
    G = V.boot(P, y, dp, 28, 2, V.B, V.SB['c3']); assert all(np.isfinite(v).all() for v in G.values()); pc = lambda g, c: [float(v) for v in np.percentile(g, c)]
    PAR = {'1. frente al control, sin memoria': ('RG-SM', 'RG-Sp-SM'), '2. frente a pesos fijos, sin memoria': ('RG-SM', 'RG-R-SM'), 'total: atención sin memoria': ('RG-SM', 'RG-S-SM'), 'tamaño': ('RG-Sp-SM', 'RG-S-SM'), 'ver el pasado sin elegir': ('RG-R-SM', 'RG-Sp-SM'), 'frente al control, con memoria': ('RG', 'RG-Sp'), 'frente a pesos fijos, con memoria': ('RG', 'RG-R'), 'pesos fijos menos control, con memoria': ('RG-R', 'RG-Sp')}
    g = {k: np.mean([G[u, s] - G[v, s] for s in sem], 0) for k, (u, v) in PAR.items()}; por_dia = lambda u, v: [float(np.mean([V.auc2(y[dp == d], P[u, s][dp == d]) - V.auc2(y[dp == d], P[v, s][dp == d]) for s in sem])) for d in range(28)]
    K = {k: {'redes': f'{u} - {v}', 'media': float(np.mean([a[u, s] - a[v, s] for s in sem])), 'ic95': pc(g[k], (2.5, 97.5)), 'ic97_5': pc(g[k], (1.25, 98.75)), 'por_semilla': [a[u, s] - a[v, s] for s in sem], 'dias_a_favor': int(sum(x > 0 for x in por_dia(u, v)))} for k, (u, v) in PAR.items()}
    dd = lambda u, v: {'media': K[u]['media'] - K[v]['media'], 'ic95': pc(g[u] - g[v], (2.5, 97.5))}; c1, c2 = '1. frente al control, sin memoria', '2. frente a pesos fijos, sin memoria'; ve = veredicto(K[c1], K[c2])
    R = {'VEREDICTO': ve, 'frase': FRASE[ve], 'gana_al_control': gana(K[c1]), 'gana_a_pesos_fijos': gana(K[c2]), 'margen': MARGEN, 'contrastes': K, 'efecto de la memoria en el empate con el control': dd(c1, 'frente al control, con memoria'), 'elegir: sin memoria menos con memoria': dd(c2, 'frente a pesos fijos, con memoria'), 'auc_media': {n: float(np.mean([a[n, s] for s in sem])) for n in ('RG', 'RG-S', 'RG-Sp', 'RG-R', 'RG-SM', 'RG-S-SM', 'RG-Sp-SM', 'RG-R-SM')}, 'auc': {f'{n}_s{s}': v for (n, s), v in a.items()}, 'filas': len(f), 'manifiesto': man, 'sha_pesos': HP, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}
    if not EN: np.savez_compressed(OM + '/pred_dudas.npz', f=f, **{f'{n}_s{s}': P[n, s].astype(np.float32) for n in NUE for s in sem})
    json.dump(R, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print('ENSAYO_OK' if EN else json.dumps(R, indent=1, ensure_ascii=False), round((time.time() - t0)/60, 1), 'min')
