"""Las 21 redes de 01_cambio_21_redes.md, tres a la vez, contando las que ya corren. Para detener: archivo ALTO_21. Uso: lanzar_21.py [lista]"""
import sys, os, time, subprocess; sys.path.insert(0, 'C:/tscmp/ext_pista')
import psutil
O, R, PY, GB = 'C:/tscmp/out/ext_pista', 'C:/tscmp/ext_pista', 'C:/venvs/tialifms/Scripts/python.exe', 6.
COLA = [('N3q20', n, s) for s in range(301, 306) for n in ('RG', 'RG-Sp')] + [('TRq20', n, s) for s in range(301, 304) for n in ('RG', 'RG-Sp')] + [('N3q20', 'RG-R', s) for s in range(301, 306)]
hecho = lambda x: os.path.exists(f'{O}/{x[0]}_{x[1]}_s{x[2]}.pista.json')


def corriendo():
    """Redes que se están entrenando ahora, las haya lanzado quien las haya lanzado (el venv abre dos procesos por red: se cuentan una vez)."""
    r = set()
    for p in psutil.process_iter(['cmdline']):
        c = p.info['cmdline'] or []; i = next((k for k, a in enumerate(c) if a.endswith('entrenar_pista.py')), None)
        if i is not None and len(c) == i + 4: r.add((c[i + 1], c[i + 2], int(c[i + 3])))
    return r


if __name__ == '__main__':
    lg = lambda *a: print(time.strftime('%d/%m %H:%M'), *a, flush=True); assert len(COLA) == len(set(COLA)) == 21
    if sys.argv[1:] == ['lista']: print(*COLA, sep='\n'); print('corriendo', corriendo()); sys.exit(0)
    import sellar_pista as SL; SL.verificar(); lanz, vistos, ant = {}, {x for x in COLA if hecho(x)}, 0; lg('21 redes; terminadas', len(vistos), 'corriendo', sorted(corriendo()))
    while True:
        viv = corriendo()
        for x in COLA:
            if hecho(x) and x not in vistos: vistos.add(x); lg('listo', *x, '| terminadas', len(vistos), 'de 21')
        if len(vistos) == 21: break
        mal = [x for x, p in lanz.items() if p.poll() not in (None, 0) and not hecho(x)]
        if mal: lg('FALLO', mal); sys.exit(1)
        if os.path.exists(R + '/ALTO_21'): lg('ALTO_21: no empiezo más'); sys.exit(2)
        falta = [x for x in COLA if not hecho(x) and x not in viv and x not in lanz]; b = psutil.sensors_battery(); ok = psutil.virtual_memory().available/2**30 >= GB and (b is None or b.power_plugged or b.percent >= 30)
        perdida = [x for x in COLA if os.path.exists(f'{O}/{x[0]}_{x[1]}_s{x[2]}.pt') and not hecho(x) and x not in viv]
        if falta and len(viv) < 3 and ok and falta[0] not in perdida:
            x = falta[0]; g = open(f'{O}/log_{x[0]}_{x[1]}_s{x[2]}.txt', 'w'); lanz[x] = subprocess.Popen([PY, '-B', '-X', 'utf8', '-W', 'ignore', R + '/entrenar_pista.py', *map(str, x)], stdout=g, stderr=subprocess.STDOUT, env=os.environ | {'HILOS': '4'}, creationflags=0x4000); lg('empieza', *x); time.sleep(45)
        time.sleep(10)
    lg('LAS 21 COMPLETAS')
