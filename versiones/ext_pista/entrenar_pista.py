"""Entrena una red con las monedas puestas. Misma receta y mismo código que ext_micro/entrenar_micro.py; solo cambian las monedas, la etiqueta y las carpetas.
Uso: entrenar_pista.py <condición> <red> <semilla>            entrenamiento real: exige reglas fijadas (SHA256SUMS.txt)
     entrenar_pista.py <condición> <red> <semilla> ensayo     respuestas inventadas en TODAS las filas y 2 épocas: sirve para probar el programa, no dice nada de las redes"""
import sys, os, json, time, hashlib; sys.path[:0] = ['C:/tscmp/ext_pista', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
import monedas as M
REDES, SEMILLAS, P = ('RG', 'RG-S', 'RG-Sp', 'RG-R', 'GRU2eg'), range(301, 306), 'C:/datos_tslif/micro_corte/c3'
if __name__ == '__main__':
    c, n, s = sys.argv[1:4]; EN = sys.argv[4:] == ['ensayo']; assert c in M.COND and n in REDES and int(s) in SEMILLAS and (EN or len(sys.argv) == 4); O = 'C:/tscmp/out/ext_pista' + ('_ensayo' if EN else ''); B = f'{O}/{c}_{n}_s{s}'
    if os.path.exists(B + '.pista.json'): print('ya hecho'); sys.exit(0)
    assert not os.path.exists(B + '.json') and not os.path.exists(B + '.pt'), 'hay una corrida sin certificar: ' + B
    if EN: man = 'ensayo'
    else: import sellar_pista as SL; man = SL.verificar()
    os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy'); import numpy as np, red_micro as RM, redes_rg2; RM._qf = lambda: np.load(P + '/qf.npy')
    F = 'C:/tscmp/ext_micro/entrenar_micro.py'; t = open(F, encoding='utf-8').read(); cam = [("'C:/datos_tslif/micro_prep'", f"'{P}'", 1), ("'C:/tscmp/out/ext_micro'", f"'{O}'", 1), ('C:/tscmp/ext_micro/REGISTRO', f'C:/tscmp/ext_pista/REGISTRO{"_ENSAYO" if EN else ""}', 2), ('D = Datos(); y = D.Y[D.ft]', f"D = __import__('monedas').poner(Datos, '{c}', inventadas={EN}); y = D.Y[D.ft]", 1)]
    for a, b, k in cam: assert t.count(a) == k, a; t = t.replace(a, b)
    ep = '2' if EN else '60'; sys.argv = [F, n, s, ep, c]
    try: exec(compile(t, F, 'exec'), {'__name__': '__main__', '__file__': F})
    except SystemExit as e: assert not e.code, e.code
    j = json.load(open(B + '.json')); h = hashlib.sha256(open(B + '.pt', 'rb').read()).hexdigest(); assert (j['red'], j['semilla'], j['epocas'], j['sha_pesos']) == (n, int(s), int(ep), h)
    json.dump({'condicion': c, 'red': n, 'semilla': int(s), 'ensayo': EN, 'manifiesto': man, 'sha_pesos': h, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}, open(B + '.pista.json.tmp', 'w'), indent=1); os.replace(B + '.pista.json.tmp', B + '.pista.json'); print('ANOTADO', c, n, s)
