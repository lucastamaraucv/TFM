"""Cola autonoma de la prueba preregistrada: entrena A, S y Sp para 5 semillas (2 trabajos simultaneos de 8 hilos) y al final ejecuta el analisis (paso 5).
Reanudable: los brazos con FIN.json se omiten. Registro: C:/tscmp/out/prueba/cola.log
"""
import subprocess, time, os, sys
PY = 'C:/venvs/tialifms/Scripts/python.exe'
SRC = 'C:/tscmp/src'
OUT = 'C:/tscmp/out/prueba'
os.makedirs(OUT, exist_ok=True)
SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]
orden = [(b, s) for s in SEEDS[:3] for b in ('A', 'S')] + [('Sp', s) for s in SEEDS[:3]] + [(b, s) for s in SEEDS[3:] for b in ('A', 'S', 'Sp')]
cola = [t for t in orden if not os.path.exists(f'{OUT}/{t[0]}_s{t[1]}/FIN.json')]
env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
lg = open(f'{OUT}/cola.log', 'a', encoding='utf-8')
def log(*a):
    lg.write(time.strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a) + '\n'); lg.flush()
log('inicio; pendientes:', cola)
corriendo = []
while cola or corriendo:
    corriendo = [(p, t) for p, t in corriendo if p.poll() is None or log('termino', t, 'codigo', p.returncode)]
    while len(corriendo) < 2 and cola:
        b, s = cola.pop(0)
        f = open(f'{OUT}/log_{b}_s{s}.txt', 'a', encoding='utf-8')
        p = subprocess.Popen([PY, '-u', f'{SRC}/entrenar_brazo.py', b, str(s), '8'], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=SRC)
        corriendo.append((p, (b, s))); log('lanzado', (b, s))
    time.sleep(20)
log('entrenamientos terminados; lanzando analisis final')
r = subprocess.run([PY, '-u', f'{SRC}/paso5_evaluar_final.py'], stdout=open(f'{OUT}/log_paso5.txt', 'a', encoding='utf-8'), stderr=subprocess.STDOUT, env=env, cwd=SRC)
log('analisis final terminado, codigo', r.returncode)
