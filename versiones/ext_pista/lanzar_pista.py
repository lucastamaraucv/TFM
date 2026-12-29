"""Lanza las redes de una tanda: tres a la vez y nunca dos GRU juntos. Se detiene con el archivo ALTO, espera si falta memoria y no empieza nada con la batería por debajo del 40 % sin enchufar.
Uso: lanzar_pista.py <tanda> [lista]     'lista' solo enseña el orden"""
import sys, os, time, subprocess; sys.path.insert(0, 'C:/tscmp/ext_pista')
import psutil
from evaluar_pista import TANDA
from entrenar_pista import REDES
O, R, PY, GB = 'C:/tscmp/out/ext_pista', 'C:/tscmp/ext_pista', 'C:/venvs/tialifms/Scripts/python.exe', 7.
COLA = lambda ta: [(c, n, s) for c, S in TANDA[ta].items() for s in S for n in REDES]       # semilla completa por semilla: si se corta, queda equilibrado


def puede():
    b = psutil.sensors_battery(); return psutil.virtual_memory().available/2**30 >= GB and (b is None or b.power_plugged or b.percent >= 40)


if __name__ == '__main__':
    ta = sys.argv[1]; q = COLA(ta); lg = lambda *a: print(time.strftime('%d/%m %H:%M'), *a, flush=True); lg(len(q), 'redes', {c: len(S) for c, S in TANDA[ta].items()})
    if sys.argv[2:] == ['lista']: [print(*x) for x in q]; sys.exit(0)
    import sellar_pista as SL; SL.verificar(); q = [x for x in q if not os.path.exists(f'{O}/{x[0]}_{x[1]}_s{x[2]}.pista.json')]; viv, mal, alto = [], [], False
    while (q or viv) and not mal:
        for p, x, g in viv[:]:
            if p.poll() is not None: g.close(); viv.remove((p, x, g)); lg('listo' if p.returncode == 0 else f'FALLO {p.returncode}', *x, '| quedan', len(q) + len(viv)); mal += [x] if p.returncode else []
        if os.path.exists(R + '/ALTO'): alto = True; q = []; lg('ALTO: no empiezo más; dejo terminar las que corren') if viv else None
        sig = next((x for x in q if x[1] != 'GRU2eg' or not any(v[1][1] == 'GRU2eg' for v in viv)), None)
        if sig and len(viv) < 3 and not mal and puede(): q.remove(sig); g = open(f'{O}/log_{sig[0]}_{sig[1]}_s{sig[2]}.txt', 'w'); viv.append((subprocess.Popen([PY, '-B', '-X', 'utf8', '-W', 'ignore', R + '/entrenar_pista.py', *map(str, sig)], stdout=g, stderr=subprocess.STDOUT, env=os.environ | {'HILOS': '4'}, creationflags=0x4000), sig, g)); lg('empieza', *sig); time.sleep(45); continue
        time.sleep(10)
    for p, x, g in viv: p.wait(); g.close(); lg('terminó', *x, p.returncode)
    falta = [x for x in COLA(ta) if not os.path.exists(f'{O}/{x[0]}_{x[1]}_s{x[2]}.pista.json')]; lg('TANDA COMPLETA' if not falta else f'PARADA; faltan {len(falta)}; fallos {mal}'); sys.exit(1 if falta else 0)
