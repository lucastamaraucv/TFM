"""Ensayo tecnico de la evaluacion y del coordinador antes del sello. Uso: ensayo_evaluacion.py reglas | cribado | final | cola
Las ETIQUETAS son inventadas en todos los modos (se sustituyen al cargar): no se consulta ningun resultado real. cribado: redes de 1 epoca, prediccion real, etiquetas inventadas. final: etiquetas y puntuaciones inventadas. cola: coordinador con tareas de mentira."""
import sys, os, json, shutil; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, runpy, comun_cs as K
modo = sys.argv[1]; H, F = 'C:/tscmp/out/ext_cs_humo', 'C:/tscmp/out/ext_cs_ensayo_eval'
if modo == 'cola':
    import coordinador_cs as CO; D = 'C:/tscmp/out/ext_cs_ensayo_cola'; shutil.rmtree(D, ignore_errors=True); os.makedirs(D); CO.O, CO.INT, CO.A = D, D + '/lanzamientos.json', D + '/'; CO.valida = lambda t: 'ok'
    open(D + '/entrenar_cs.py', 'w').write("import sys,os,time\nb,s=sys.argv[1:]; d=f'C:/tscmp/out/ext_cs_ensayo_cola/{b}_s{s}'; os.makedirs(d,exist_ok=True); time.sleep(3)\nif s=='2' and not os.path.exists(d+'/x'): open(d+'/x','w').close(); os._exit(-1073741510)\nif s=='8': time.sleep(60)\nif s=='9': raise ValueError('fallo propio')\nopen(d+'/FIN.json','w').write('{}')\n")
    n = lambda: {k: v['n'] for k, v in K.leer(CO.INT).items()}; T = lambda *s: [('entrenar_cs.py', 'CS', i) for i in s]
    def sale(*s):
        try: CO.cola(T(*s), 0); return 0
        except SystemExit as e: return e.code
    ok = sale(1, 2, 3, 4) == 0 and n() == {'CS_s1': 1, 'CS_s2': 2, 'CS_s3': 1, 'CS_s4': 1}; print('corte externo reintentado:', ok); ok2 = sale(8, 9) == 3 and CO.contar('ext_cs_ensayo_cola', 'python') == 0; print('fallo propio detiene y no deja hijos:', ok2); ok3 = sale(9) == 3 and n()['CS_s9'] == 1; print('reiniciar tras fallo propio no relanza:', ok3)
    print('entrenamientos detectados', CO.contar('entrenar_|todos_los_dias|sintetico_', 'python'), '| cadena A1R', CO.contar('cadena_foco_an', 'bash')); ok = ok and ok2 and ok3; print('RESULTADO', 'TODO OK' if ok else 'FALLA'); sys.exit(not ok)
import entrenar_cs as CS, entrenar_ctx as C, sellar_cs as SE, red_cs as N, tia1s_modelo as TM
if modo == 'reglas':
    import decidir_sintetico_cs as DS
    m = dict(auc=.86, auc_P=.9, auc_H=.88, auc_N=.5, pos_aporte=.1, corr_lambda=.9, lambda_H=.6, lambda_P=.1, signo_recuperado=.95, desv_N=.02); x = dict(pos_aporte_estricto=.8, auc_P_z0=.9); casos = {'bueno': ({}, {}), 'z0 flojo': ({}, {'auc_P_z0': .86}), 'no localiza': ({'pos_aporte': .99}, {'pos_aporte_estricto': .69}), 'lambda constante': ({'corr_lambda': None}, {}), 'H flojo': ({'auc_H': .84}, {})}
    r = {n: all(DS.cumple(m | a, x | b).values()) for n, (a, b) in casos.items()}; print(r); sys.exit(r != {'bueno': True, 'z0 flojo': False, 'no localiza': False, 'lambda constante': False, 'H flojo': False})
SE.verificar = lambda: True; shutil.rmtree(F, ignore_errors=True); vb = K.validar_btc
for b in N.MODOS:
    for s in C.SEMS: d = f'{F}/{b}_s{s}'; os.makedirs(d); shutil.copy(f'{H}/{b}_s20261022/pesos.pt', d); j = json.load(open(f'{H}/{b}_s20261022/FIN.json')); K.guardar(d + '/FIN.json', j | {'semilla': s, 'manifiesto': K.manifiesto()})
CS.OUT = F; K.validar_btc = lambda b, s, base=F, epocas=1: vb(b, s, base, 1); K.decision = lambda e: True; pre, y, g = TM.preparar_datos, {}, np.random.default_rng(1)
def pd(*a, **k): S = pre(*a, **k); y['Y'] = S['Y'] = np.random.default_rng(2).integers(0, 2, len(S['Y'])).astype(S['Y'].dtype); return S
TM.preparar_datos = pd
if modo == 'final': TM.predecir = lambda red, X, f, T, lote=1024: 1/(1 + np.exp(-(1.5*(y['Y'][f] - .5) + g.normal(size=len(f))))).astype(np.float32); C.auditar = lambda *a: {'auc_z0': .8, 'rms_delta': .1, 'std_lambda': .1, 'media_lambda': .5}
sys.argv = ['evaluar_cs.py', modo]; runpy.run_path('C:/tscmp/ext_cs/evaluar_cs.py', run_name='__main__')
