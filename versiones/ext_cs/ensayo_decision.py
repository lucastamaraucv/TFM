"""Ensayo de la decision del sintetico de principio a fin con seis resultados inventados (carpeta aparte) y del recalculo del veredicto final. No usa resultados reales."""
import sys, os, json, shutil; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import comun_cs as K, sintetico_cs as T, decidir_sintetico_cs as DS, evaluar_cs as V
D = 'C:/tscmp/out/ext_cs_ensayo_dec'; shutil.rmtree(D, ignore_errors=True); os.makedirs(D); K.OS = T.OUT = DS.D = D; K.validar_sintetico.__defaults__ = (D,); base = K.leer('C:/tscmp/out/ext_cs_sintetico_humo/CS_s1.json'); ok = []
bueno = dict(auc=.86, auc_P=.9, auc_H=.88, auc_N=.5, pos_aporte=.8, corr_lambda=.9, lambda_H=.6, lambda_P=.1, signo_recuperado=.95, desv_N=.02)
for b in ('CS', 'CS-R'):
    for s in K.SIN:
        p = f'{D}/{b}_s{s}_pesos.pt'; shutil.copy('C:/tscmp/out/ext_cs_sintetico_humo/CS_s1_pesos.pt', p); m = base['metricas'] | bueno | ({'auc': .77} if b == 'CS-R' else {'auc_H': .84} if s == K.SIN[2] else {})
        K.guardar(f'{D}/{b}_s{s}.json', base | {'manifiesto': K.manifiesto(), 'brazo': b, 'semilla': s, 'parametros': K.PARAMETROS[b], 'metricas': m, 'extra': base['extra'] | {'auc_P_z0': .9, 'pos_aporte_estricto': .8}, 'historial': [[i, 0., 0., 0.] for i in range(200, 4001, 200)], 'sha_pesos': K.sha(p), 'sha_codigo': {f: T.sha(f) for f in T.COD}})
K.guardar(D + '/DECISION.json', {'manifiesto': K.manifiesto(), 'entradas': K.entradas('sintetico')} | DS.veredicto()); ok.append(('2 de 3 semillas buenas avanza', K.decision('sintetico') is True))
def rechaza(cambio):
    r = K.leer(D + '/DECISION.json'); K.guardar(D + '/DECISION.json', r | cambio)
    try: K.decision('sintetico'); x = False
    except AssertionError: x = True
    K.guardar(D + '/DECISION.json', r); return x
ok.append(('rechaza un veredicto cambiado', rechaza({'AVANZA_A_BTC': False}))); ok.append(('rechaza otro sello', rechaza({'manifiesto': 'x'})))
r = K.leer(f'{D}/CS_s{K.SIN[0]}.json'); r['metricas']['auc_H'] = .84; K.guardar(f'{D}/CS_s{K.SIN[0]}.json', r); ok.append(('rechaza una decision si cambia un resultado', rechaza({}))); ok.append(('con 1 de 3 no avanza', DS.veredicto()['AVANZA_A_BTC'] is False))
e = K.leer('C:/tscmp/out/ext_cs_ensayo_eval/EVALUACION_final.json'); c = e['contrastes']; c['CS-A1 (parejas)'] |= {'media': .003, 'favorables': 5, 'ic98_75': [.001, .005]}; c['CS-CS-B (ensamble)'] |= {'dif': .002, 'ic98_75': [.001, .003]}; c['CS-CS-R (ensamble)'] |= {'ic98_75': [-.0004, .001]}; c['CTX-CS (parejas)'] |= {'media': .0015}
ok.append(('candidata si cumple las cuatro (precio justo en 0,0015)', V.veredicto(e)['ES_CANDIDATA'] is True)); c['CTX-CS (parejas)']['media'] = .00151; ok.append(('no candidata con precio 0,00151', V.veredicto(e)['ES_CANDIDATA'] is False)); c['CTX-CS (parejas)']['media'] = .001; c['CS-A1 (parejas)']['favorables'] = 3; ok.append(('no candidata con 3 de 5 semillas', V.veredicto(e)['ES_CANDIDATA'] is False))
for n, v in ok: print('OK   ' if v else 'FALLA', n)
print('RESULTADO', 'TODO OK' if all(v for _, v in ok) else 'FALLA'); sys.exit(not all(v for _, v in ok))
