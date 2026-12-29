"""Evaluación única de 00_reglas_neurona.md. Uso: evaluar_neurona.py real | ensayo   (el ensayo usa etiquetas inventadas, las redes del ensayo y pocas filas)"""
import sys, os, json, time; sys.path[:0] = ['C:/tscmp/ext_neurona', 'C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
SEM, MARGEN = (201, 202, 203), .0005
FA = {'TS-LIF RINDE MÁS': 'En ese mes, RG rindió más con neuronas TS-LIF que con LIF simples', 'LIF RINDE MÁS': 'En ese mes, RG rindió más con neuronas LIF simples', 'PRÁCTICAMENTE IGUAL': 'En ese mes, RG rindió prácticamente igual con las dos neuronas', 'SIN CONCLUSIÓN': 'La prueba no permite decidir'}
FB = {'AYUDA MÁS CON TS-LIF': 'La atención ayudó más con TS-LIF', 'AYUDA MÁS CON LIF': 'La atención ayudó más con LIF', 'PRÁCTICAMENTE IGUAL': 'La atención ayudó prácticamente lo mismo con las dos neuronas', 'SIN CONCLUSIÓN': 'La prueba no permite decidir'}
dentro = lambda c: -MARGEN <= c['ic97_5'][0] and c['ic97_5'][1] <= MARGEN
arriba = lambda c: min(c['por_semilla']) > 0 and c['ic97_5'][0] > 0
abajo = lambda c: max(c['por_semilla']) < 0 and c['ic97_5'][1] < 0


def neurona(c): return 'TS-LIF RINDE MÁS' if arriba(c) and c['media'] >= MARGEN else 'LIF RINDE MÁS' if abajo(c) and c['media'] <= -MARGEN else 'PRÁCTICAMENTE IGUAL' if dentro(c) else 'SIN CONCLUSIÓN'
def atencion(c): return 'AYUDA MÁS CON TS-LIF' if arriba(c) else 'AYUDA MÁS CON LIF' if abajo(c) else 'PRÁCTICAMENTE IGUAL' if dentro(c) else 'SIN CONCLUSIÓN'
def frase_b(c): v = atencion(c); return FB[v] + (', por una diferencia muy pequeña' if v.startswith('AYUDA') and abs(c['media']) < MARGEN else '')


if __name__ == '__main__':
    assert sys.argv[1:] in (['real'], ['ensayo']); EN = sys.argv[1] == 'ensayo'; OM = 'C:/tscmp/out/ext_neurona' + ('_ensayo' if EN else ''); SAL = OM + ('/ENSAYO.json' if EN else '/EVALUACION_NEURONA.json'); assert EN or not os.path.exists(SAL), 'ya evaluado'
    import evaluar_tiempo as V, redes_neurona as RN, sellar_neurona as SM, numpy as np, torch; torch.set_num_threads(int(os.environ.get('HILOS', 12))); t0 = time.time(); man = 'ensayo' if EN else SM.verificar(); NUE = tuple(RN.NPAR); sem = (201,) if EN else SEM; HP = {}
    for n in NUE:                                                                        # las redes tienen que estar completas antes de mirar nada
        for s in sem: b = f'{OM}/c3_{n}_s{s}'; j, k = json.load(open(b + '.json')), json.load(open(b + '.fin.json')); assert (j['red'], j['semilla'], j['epocas'], j['parametros'], j['sha_pesos'], k['manifiesto'], k['ensayo'], k['sha_pesos']) == (n, s, 2 if EN else 60, RN.NPAR[n], SM.sha(b + '.pt'), man, EN, j['sha_pesos']), b; HP[f'{n}_s{s}'] = j['sha_pesos']
    D = V.datos('c3'); f = D.fm; z = np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); assert np.array_equal(z['f'], f); q = np.arange(len(f)) if not EN else np.sort(np.random.default_rng(1).choice(len(f), 40_000, replace=False)); f = f[q]
    y = np.random.default_rng(2).integers(0, 2, len(f)).astype(np.float64) if EN else D.Y[f].astype(np.float64); dias = np.unique(D.dd[f]); dp = np.searchsorted(dias, D.dd[f]); assert len(dias) == 28; P, a = {}, {}
    e1 = {k[3:]: v for k, v in json.load(open('C:/tscmp/out/ext_rg_tiempo/EVALUACION_TIEMPO.json', encoding='utf-8'))['auc'].items() if k.startswith('c3_')}
    for n in ('RG', 'RG-S'):
        for s in sem: P[n, s] = z[f'{n}_s{s}'][q].astype(np.float64); a[n, s] = V.auc2(y, P[n, s]); assert EN or abs(a[n, s] - e1[f'{n}_s{s}']) < 1e-6, (n, s)
    for n in NUE:
        for s in sem: red = V.RM.CATALOGO[n](D.q9); red.load_state_dict(torch.load(f'{OM}/c3_{n}_s{s}.pt'), strict=True); P[n, s] = V.T.predecir(red, D, f)['z'].astype(np.float64); a[n, s] = V.auc2(y, P[n, s]); print(time.strftime('%H:%M:%S'), n, s, 'puntuada', round(time.time() - t0), 's', flush=True)
    G = V.boot(P, y, dp, 28, 2, V.B, V.SB['c3']); assert all(np.isfinite(v).all() for v in G.values()); pc = lambda g, c: [float(v) for v in np.percentile(g, c)]
    AD = {(n, s): np.array([V.auc2(y[dp == d], P[n, s][dp == d]) for d in range(28)]) for n, s in P}
    PAR = {'(a) neurona: RG - RG-LIF': {'RG': 1, 'RG-LIF': -1}, '(b) atención según la neurona': {'RG': 1, 'RG-S': -1, 'RG-LIF': -1, 'RG-S-LIF': 1}, 'neurona sin atención: RG-S - RG-S-LIF': {'RG-S': 1, 'RG-S-LIF': -1}, 'atención con TS-LIF: RG - RG-S': {'RG': 1, 'RG-S': -1}, 'atención con LIF: RG-LIF - RG-S-LIF': {'RG-LIF': 1, 'RG-S-LIF': -1}}
    suma = lambda T, c, s: sum(w*T[n, s] for n, w in c.items()); K = {}
    for k, c in PAR.items(): g = np.mean([suma(G, c, s) for s in sem], 0); ps = [float(suma(a, c, s)) for s in sem]; K[k] = {'media': float(np.mean(ps)), 'ic95': pc(g, (2.5, 97.5)), 'ic97_5': pc(g, (1.25, 98.75)), 'por_semilla': ps, 'dias_a_favor': int((np.mean([suma(AD, c, s) for s in sem], 0) > 0).sum())}
    A, B = K['(a) neurona: RG - RG-LIF'], K['(b) atención según la neurona']
    R = {'VEREDICTO (a)': neurona(A), 'frase (a)': FA[neurona(A)], 'VEREDICTO (b)': atencion(B), 'frase (b)': frase_b(B), 'margen': MARGEN, 'contrastes': K, 'auc_media': {n: float(np.mean([a[n, s] for s in sem])) for n in ('RG', 'RG-S', *NUE)}, 'auc': {f'{n}_s{s}': v for (n, s), v in a.items()}, 'filas': len(f), 'manifiesto': man, 'sha_pesos': HP, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}
    if not EN: np.savez_compressed(OM + '/pred_neurona.npz', f=f, **{f'{n}_s{s}': P[n, s].astype(np.float32) for n in NUE for s in sem})
    json.dump(R, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print('ENSAYO_OK' if EN else json.dumps(R, indent=1, ensure_ascii=False), round((time.time() - t0)/60, 1), 'min')
