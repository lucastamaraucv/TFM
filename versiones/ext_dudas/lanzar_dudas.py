"""Las 9 redes de 00_reglas_dudas.md, tres a la vez, y después la evaluación y las monedas. Primero las 6 que deciden. Para detener: archivo ALTO."""
import sys, os, time, subprocess; sys.path.insert(0, 'C:/tscmp/ext_dudas')
import psutil, sellar_dudas as SM
O, R, PY, GB = 'C:/tscmp/out/ext_dudas', 'C:/tscmp/ext_dudas', 'C:/venvs/tialifms/Scripts/python.exe', 6.
COLA = [(n, s) for s in (201, 202, 203) for n in ('RG-Sp-SM', 'RG-R-SM')] + [('RG-R', s) for s in (201, 202, 203)]; hecho = lambda x: os.path.exists(f'{O}/c3_{x[0]}_s{x[1]}.fin.json'); lg = lambda *a: print(time.strftime('%d/%m %H:%M'), *a, flush=True)
if __name__ == '__main__':
    lg('huella', SM.verificar()); lanz, vistos = {}, {x for x in COLA if hecho(x)}; lg('empiezan las 9; terminadas', len(vistos))
    while True:
        for x in COLA:
            if hecho(x) and x not in vistos: vistos.add(x); lg('listo', *x, '| terminadas', len(vistos), 'de 9')
        if len(vistos) == 9: break
        mal = [x for x, p in lanz.items() if p.poll() is not None and not hecho(x)]
        if mal: lg('FALLO', mal); sys.exit(1)
        if os.path.exists(R + '/ALTO'): lg('ALTO: no empiezo más'); sys.exit(2)
        viv = [x for x, p in lanz.items() if p.poll() is None]; falta = [x for x in COLA if not hecho(x) and x not in lanz]; b = psutil.sensors_battery(); ok = psutil.virtual_memory().available/2**30 >= GB and (b is None or b.power_plugged or b.percent >= 30)
        if falta and len(viv) < 3 and ok:
            x = falta[0]; g = open(f'{O}/log_{x[0]}_s{x[1]}.txt', 'w'); lanz[x] = subprocess.Popen([PY, '-B', '-X', 'utf8', '-W', 'ignore', R + '/entrenar_dudas.py', x[0], str(x[1])], stdout=g, stderr=subprocess.STDOUT, env=os.environ | {'HILOS': '4'}, creationflags=0x4000); lg('empieza', *x); time.sleep(45)
        time.sleep(10)
    lg('LAS 9 COMPLETAS'); [p.wait() for p in lanz.values()]
    for p, a in (('evaluar_dudas.py', ['real']), ('monedas_sin_elegir.py', ['real'])):
        lg('empieza', p); r = subprocess.run([PY, '-B', '-X', 'utf8', '-W', 'ignore', f'{R}/{p}', *a]).returncode; lg('fin', p, 'código', r)
        if r: sys.exit(r)
    lg('TODO TERMINADO')
