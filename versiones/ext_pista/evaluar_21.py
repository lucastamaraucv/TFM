"""Evalúa las 21 redes de 01_cambio_21_redes.md con el código ya fijado de evaluar_pista.py. Solo cambian la lista de redes y los nombres de salida. Uso: evaluar_21.py real | ensayo"""
import sys, hashlib
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
F = 'C:/tscmp/ext_pista/evaluar_pista.py'; t = open(F, encoding='utf-8').read(); assert sys.argv[1:] in (['real'], ['ensayo'])
for l in open('C:/tscmp/ext_pista/HUELLAS_21.txt', encoding='utf-8'):
    if ' *' in l: h, f = l.rstrip('\n').split(' *'); assert hashlib.sha256(open(f, 'rb').read()).hexdigest() == h, f
def c(a, b, k):
    global t; assert t.count(a) == k, (a, t.count(a)); t = t.replace(a, b)
c('from entrenar_pista import REDES, P', "from entrenar_pista import P\nRX = {'N3q20': ('RG', 'RG-Sp', 'RG-R'), 'TRq20': ('RG', 'RG-Sp')}", 1)
c("{'N3q20': range(301, 306), 'N2q20': range(301, 304), 'TRq20': range(301, 304)}", "{'N3q20': range(301, 306), 'TRq20': range(301, 304)}", 1)
c('{c: (301,) for c in M.COND}', '{c: (301,) for c in RX}', 1); c('REDES', 'RX[c]', 5); c('/EVALUACION_{"ENSAYO" if EN else ta}.json', '/EVALUACION_21{"_ENSAYO" if EN else ""}.json', 1); c('/pred_{c}.npz', '/pred21_{c}.npz', 1)
sys.argv = [F, 'real', '1'] if sys.argv[1] == 'real' else [F, 'ensayo']; exec(compile(t, F, 'exec'), {'__name__': '__main__', '__file__': F})
