"""Las 6 redes de 00_reglas_neurona.md y después la evaluación. A la vez que R64: una mientras entrena, dos mientras evalúa y tres cuando termina. Para detener: archivo ALTO."""
import sys, os, time, subprocess; sys.path.insert(0, 'C:/tscmp/ext_neurona')
import psutil, sellar_neurona as SM
O, R, PY, GB = 'C:/tscmp/out/ext_neurona', 'C:/tscmp/ext_neurona', 'C:/venvs/tialifms/Scripts/python.exe', 5.
COLA = [(n, s) for s in (201, 202, 203) for n in ('RG-LIF', 'RG-S-LIF')]; hecho = lambda x: os.path.exists(f'{O}/c3_{x[0]}_s{x[1]}.fin.json'); lg = lambda *a: print(time.strftime('%d/%m %H:%M'), *a, flush=True)


def cupo():
    """Cuántas redes mías caben ahora según lo que haga R64."""
    c = ' '.join(' '.join(p.info['cmdline'] or []) for p in psutil.process_iter(['name', 'cmdline']) if (p.info['name'] or '').lower() == 'python.exe'); return 1 if 'entrenar_' + 'r64' in c else 2 if 'evaluar_' + 'r64' in c else 3


if __name__ == '__main__':
    lg('huella', SM.verificar()); lanz, vistos = {}, {x for x in COLA if hecho(x)}; lg('empiezan las 6; terminadas', len(vistos))
    while True:
        for x in COLA:
            if hecho(x) and x not in vistos: vistos.add(x); lg('listo', *x, '| terminadas', len(vistos), 'de 6')
        if len(vistos) == 6: break
        mal = [x for x, p in lanz.items() if p.poll() is not None and not hecho(x)]
        if mal: lg('FALLO', mal); sys.exit(1)
        if os.path.exists(R + '/ALTO'): lg('ALTO: no empiezo más'); sys.exit(2)
        viv = [x for x, p in lanz.items() if p.poll() is None]; falta = [x for x in COLA if not hecho(x) and x not in lanz]; b = psutil.sensors_battery(); ok = psutil.virtual_memory().available/2**30 >= GB and (b is None or b.power_plugged or b.percent > 35)
        if falta and ok and len(viv) < cupo():
            x = falta[0]; g = open(f'{O}/log_{x[0]}_s{x[1]}.txt', 'w'); lanz[x] = subprocess.Popen([PY, '-B', '-X', 'utf8', '-W', 'ignore', R + '/entrenar_neurona.py', x[0], str(x[1])], stdout=g, stderr=subprocess.STDOUT, env=os.environ | {'HILOS': '4'}, creationflags=0x4000); lg('empieza', *x); time.sleep(45)
        time.sleep(10)
    lg('LAS 6 COMPLETAS'); [p.wait() for p in lanz.values()]
    r = subprocess.run([PY, '-B', '-X', 'utf8', '-W', 'ignore', f'{R}/evaluar_neurona.py', 'real'], env=os.environ | {'HILOS': '6' if cupo() < 3 else '12'}).returncode; lg('evaluación, código', r)
    if r: sys.exit(r)
    lg('TODO TERMINADO')
