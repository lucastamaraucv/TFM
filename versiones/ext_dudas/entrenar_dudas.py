"""Entrena RG-Sp-SM, RG-R-SM o RG-R en el corte c3 con ext_micro/entrenar_micro.py. Uso: entrenar_dudas.py <red> <semilla> [ensayo]   (ensayo: 2 épocas y etiquetas inventadas; no dice nada de las redes)"""
import sys, os, json, time, hashlib; sys.path[:0] = ['C:/tscmp/ext_dudas', 'C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
REDES, SEM, P, NPAR = ('RG-Sp-SM', 'RG-R-SM', 'RG-R'), ('201', '202', '203'), 'C:/datos_tslif/micro_corte/c3', {'RG-Sp-SM': 57803, 'RG-R-SM': 54531, 'RG-R': 54531}
if __name__ == '__main__':
    n, s = sys.argv[1:3]; EN = sys.argv[3:] == ['ensayo']; assert n in REDES and s in SEM and (EN or len(sys.argv) == 3); O = 'C:/tscmp/out/ext_dudas' + ('_ensayo' if EN else ''); B = f'{O}/c3_{n}_s{s}'
    if os.path.exists(B + '.fin.json'): print('ya hecho'); sys.exit(0)
    assert not os.path.exists(B + '.json') and not os.path.exists(B + '.pt'), 'hay una corrida sin certificar: ' + B
    import sellar_dudas as SM; man = 'ensayo' if EN else SM.verificar()
    os.environ.update(FILAS='filas_fin.npz', SEG='X21.npy', FINO='fino2.npy'); import numpy as np, red_micro as RM, redes_dudas; RM._qf = lambda: np.load(P + '/qf.npy')
    F = 'C:/tscmp/ext_micro/entrenar_micro.py'; t = open(F, encoding='utf-8').read(); cam = [("'C:/datos_tslif/micro_prep'", f"'{P}'", 1), ("'C:/tscmp/out/ext_micro'", f"'{O}'", 1), ('C:/tscmp/ext_micro/REGISTRO', f'C:/tscmp/ext_dudas/REGISTRO{"_ENSAYO" if EN else ""}', 2)]
    if EN: cam.append(('D = Datos(); y = D.Y[D.ft]', 'D = Datos(); D.Y = np.random.default_rng(9).integers(0, 2, len(D.Y)).astype(D.Y.dtype); y = D.Y[D.ft]', 1))
    for a, b, k in cam: assert t.count(a) == k, a; t = t.replace(a, b)
    ep = '2' if EN else '60'; sys.argv = [F, n, s, ep, 'c3']
    try: exec(compile(t, F, 'exec'), {'__name__': '__main__', '__file__': F})
    except SystemExit as e: assert not e.code, e.code
    j = json.load(open(B + '.json')); h = hashlib.sha256(open(B + '.pt', 'rb').read()).hexdigest(); assert (j['red'], j['semilla'], j['epocas'], j['parametros'], j['seg'], j['fino'], j['filas'], j['sha_pesos']) == (n, int(s), int(ep), NPAR[n], 'X21.npy', 'fino2.npy', 'filas_fin.npz', h)
    json.dump({'corte': 'c3', 'red': n, 'semilla': int(s), 'ensayo': EN, 'manifiesto': man, 'sha_pesos': h, 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}, open(B + '.fin.json.tmp', 'w'), indent=1); os.replace(B + '.fin.json.tmp', B + '.fin.json'); print('ANOTADO', n, s)
