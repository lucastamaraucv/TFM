"""Las 6 redes de 00_reglas_memoria.md, tres a la vez. Espera a que exista el veredicto de las 21. Para detener: archivo ALTO."""
import sys, os, time, subprocess; sys.path.insert(0, 'C:/tscmp/ext_memoria')
import psutil, sellar_memoria as SM
O, R, PY, GB = 'C:/tscmp/out/ext_memoria', 'C:/tscmp/ext_memoria', 'C:/venvs/tialifms/Scripts/python.exe', 6.
COLA = [(n, s) for s in (201, 202, 203) for n in ('RG-SM', 'RG-S-SM')]; hecho = lambda x: os.path.exists(f'{O}/c3_{x[0]}_s{x[1]}.fin.json'); lg = lambda *a: print(time.strftime('%d/%m %H:%M'), *a, flush=True)
if __name__ == '__main__':
    SM.verificar(); lg('esperando el veredicto de las 21')
    while not os.path.exists('C:/tscmp/out/ext_pista/EVALUACION_21.json'):
        if os.path.exists(R + '/ALTO'): lg('ALTO'); sys.exit(2)
        time.sleep(15)
    time.sleep(20); lanz, vistos = {}, {x for x in COLA if hecho(x)}; lg('empiezan las 6; terminadas', len(vistos))
    while True:
        for x in COLA:
            if hecho(x) and x not in vistos: vistos.add(x); lg('listo', *x, '| terminadas', len(vistos), 'de 6')
        if len(vistos) == 6: break
        mal = [x for x, p in lanz.items() if p.poll() is not None and not hecho(x)]
        if mal: lg('FALLO', mal); sys.exit(1)
        if os.path.exists(R + '/ALTO'): lg('ALTO: no empiezo más'); sys.exit(2)
        viv = [x for x, p in lanz.items() if p.poll() is None]; falta = [x for x in COLA if not hecho(x) and x not in lanz]; b = psutil.sensors_battery(); ok = psutil.virtual_memory().available/2**30 >= GB and (b is None or b.power_plugged or b.percent >= 30)
        if falta and len(viv) < 3 and ok:
            x = falta[0]; g = open(f'{O}/log_{x[0]}_s{x[1]}.txt', 'w'); lanz[x] = subprocess.Popen([PY, '-B', '-X', 'utf8', '-W', 'ignore', R + '/entrenar_memoria.py', x[0], str(x[1])], stdout=g, stderr=subprocess.STDOUT, env=os.environ | {'HILOS': '4'}, creationflags=0x4000); lg('empieza', *x); time.sleep(45)
        time.sleep(10)
    lg('LAS 6 COMPLETAS')
