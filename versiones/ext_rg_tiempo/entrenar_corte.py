"""ext_micro/entrenar_micro.py con los datos de un corte temporal. Misma receta y mismo código: solo cambian la carpeta de datos, la de salida y el registro.
Comprueba las huellas antes de entrenar y deja anotado con qué corte, protocolo y datos se entrenó cada red. Uso: entrenar_corte.py <corte> <red> <semilla>"""
import sys, os, json, time; sys.path[:0] = ['C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import sellar_tiempo as SL
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
c, n, s = sys.argv[1:4]; assert c in ('c1', 'c2', 'c3') and s in ('201', '202', '203'); P, O = f'C:/datos_tslif/micro_corte/{c}', 'C:/tscmp/out/ext_rg_tiempo'; B = f'{O}/{c}_{n}_s{s}'
if os.path.exists(B + '.corte.json'): print('ya hecho'); sys.exit(0)
assert not os.path.exists(B + '.json') and not os.path.exists(B + '.pt'), 'hay una corrida sin certificar: ' + B
h = SL.verificar(c); os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy')
import numpy as np, red_micro as RM, redes_rg2; RM._qf = lambda: np.load(P + '/qf.npy')
F = 'C:/tscmp/ext_micro/entrenar_micro.py'; t = open(F, encoding='utf-8').read(); cam = (("'C:/datos_tslif/micro_prep'", f"'{P}'", 1), ("'C:/tscmp/out/ext_micro'", f"'{O}'", 1), ('C:/tscmp/ext_micro/REGISTRO', 'C:/tscmp/ext_rg_tiempo/REGISTRO', 2))
for a, b, k in cam: assert t.count(a) == k, a; t = t.replace(a, b)
sys.argv = [F, n, s, '60', c]
try: exec(compile(t, F, 'exec'), {'__name__': '__main__', '__file__': F})
except SystemExit as e: assert not e.code, e.code
j = json.load(open(B + '.json')); assert (j['seg'], j['fino'], j['filas'], j['epocas']) == ('X21.npy', 'fino2.npy', 'filas_fin.npz', 60) and j['red'] == n and j['semilla'] == int(s) and j['sha_pesos'] == SL.sha(B + '.pt'); json.dump({'corte': c, 'red': n, 'semilla': int(s), 'manifiesto': h, 'sha_pesos': j['sha_pesos'], 'datos': {f: SL.anotadas()[f'{P}/{f}'] for f in SL.DAT}, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}, open(B + '.corte.json.tmp', 'w'), indent=1); os.replace(B + '.corte.json.tmp', B + '.corte.json'); print('ANOTADO', c, n, s)
