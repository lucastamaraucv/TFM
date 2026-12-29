"""Coordinador unico de TS-LIF-CTX (sustituye a ejecutar_ctx.sh). Uso: python -B -X utf8 coordinador_ctx.py <sintetico|btc2|btc5|final>
Hasta 3 procesos sinteticos o 2 de BTC a la vez, 4 hilos cada uno, nunca con otro entrenamiento del proyecto. Bloqueo exclusivo. Decide o evalua solo con la etapa COMPLETA.
Un reintento identico si el proceso se corto desde fuera (codigo distinto de 0 sin Traceback ni ABORTA en su registro). Cualquier otro fallo detiene la etapa.
Hora limite (22/12): no se inicia una corrida que, por su duracion prevista, pase de las 05:10; a esa hora las de BTC paran al acabar la epoca con su checkpoint y la etapa queda PENDIENTE (codigo 8)."""
import sys, os, json, time, subprocess, datetime as dt
A, O, OS = 'C:/tscmp/ext_ctx/', 'C:/tscmp/out/ext_ctx', 'C:/tscmp/out/ext_ctx_sintetico'; PY = ['C:/venvs/tialifms/Scripts/python.exe', '-B', '-X', 'utf8', '-W', 'ignore']; LOCK = O + '/COORDINADOR.lock'
LIMITE = dt.datetime(2026, 12, 22, 5, 10); SIN = ('CTX', 'CTX-R', 'CTX-F', 'A1', 'CTX-M', 'CTX-C', 'Sp', 'S', 'LSTM', 'GRU'); BTC = ('CTX', 'CTX-R', 'LSTM36-P', 'LSTM48-EMA'); S5 = (20261022, 20262022, 20263022, 20264022, 20265022)


def nota(*s):
    t = time.strftime('%d/%m_%H:%M:%S ') + ' '.join(map(str, s)); print(t, flush=True); open(O + '/jobs.log', 'a', encoding='utf-8').write(t + '\n')
def ajenos():
    q = "@(Get-CimInstance Win32_Process | ? { $_.Name -like 'python*' -and $_.CommandLine -match 'entrenar_|todos_los_dias|sintetico_ctx' }).Count"
    return int(subprocess.run(['powershell', '-NoProfile', '-Command', q], capture_output=True, text=True, check=True).stdout.strip())
def paso(*a):
    r = subprocess.run(PY + list(a), cwd=A).returncode
    if r: nota('PASO_FALLA', a[0], r); sys.exit(r)
def es_si(f, k):
    if json.load(open(f, encoding='utf-8'))[k] is not True: nota('NO_AVANZA', k); sys.exit(7)
def fin(t): return f'{OS}/{t[1]}_s{t[2]}.json' if t[0] == 'sintetico_ctx.py' else f'{O}/{t[1]}_s{t[2]}/FIN.json'
def reg(t): return f'{O}/log_{t[1]}_s{t[2]}.txt'


def cola(tareas, n, escalon, prev):
    pend, viv, ini = [t for t in tareas if not os.path.exists(fin(t))], {}, {}; ult = 0; pendiente = False; nota('COLA', len(pend), 'de', len(tareas), '| a la vez', n)
    while pend or viv:
        for p in [p for p in viv if p.poll() is not None]:
            t = viv.pop(p); ok = p.returncode == 0 and os.path.exists(fin(t)); nota('FIN' if ok else f'FALLA({p.returncode})', t[1], t[2], f'{(time.time() - ini[t]) / 60:.1f} min')
            if ok: prev[t[1]] = max(prev.get(t[1], 0) if t[1] in vistos else 0, time.time() - ini[t]); vistos.add(t[1]); continue
            if p.returncode == 6: pendiente = True; continue
            tx = open(reg(t), encoding='utf-8', errors='replace').read()
            if 'Traceback' in tx or 'ABORTA' in tx or t in reint: nota('ETAPA_DETENIDA', t); [subprocess.run(['taskkill', '/T', '/F', '/PID', str(q.pid)], capture_output=True) for q in viv]; sys.exit(3)
            reint.add(t); pend.insert(0, t); nota('REINTENTO por corte externo', t)
        if dt.datetime.now() >= LIMITE and tareas[0][0] == 'entrenar_ctx.py' and viv and not os.path.exists(O + '/STOP_ALL'): open(O + '/STOP_ALL', 'w').write('hora limite'); nota('HORA_LIMITE: parada ordenada')
        if pend and len(viv) < n and time.time() - ult >= escalon:
            k = next((i for i, t in enumerate(pend) if dt.datetime.now() + dt.timedelta(seconds=prev.get(t[1], 0)) < LIMITE), None)
            if k is None: pendiente = True; nota('SIN_TIEMPO', len(pend), 'corridas quedan pendientes'); pend = []
            else: t = pend.pop(k); ult = ini[t] = time.time(); viv[subprocess.Popen(PY + [A + t[0], t[1], str(t[2])], cwd=A, stdout=open(reg(t), 'a', encoding='utf-8'), stderr=subprocess.STDOUT)] = t; nota('INICIO', t[1], t[2])
        time.sleep(2)
    if os.path.exists(O + '/STOP_ALL') and open(O + '/STOP_ALL').read() == 'hora limite': os.remove(O + '/STOP_ALL')
    if pendiente or any(not os.path.exists(fin(t)) for t in tareas): nota('ETAPA_PENDIENTE'); sys.exit(8)


if __name__ == '__main__':
    et = sys.argv[1]; os.makedirs(O, exist_ok=True); os.makedirs(OS, exist_ok=True); vistos, reint = set(), set()
    try: os.mkdir(LOCK)
    except FileExistsError: print('YA_HAY_COORDINADOR'); sys.exit(1)
    try:
        if ajenos(): nota('OTRO_ENTRENAMIENTO_EN_MARCHA'); sys.exit(5)
        if os.path.exists(O + '/STOP_ALL'): nota('STOP_ALL presente'); sys.exit(6)
        paso('sellar_ctx.py'); nota('ETAPA', et); panel = lambda: paso('C:/tscmp/ext_r77_pg1/hash_entrada_r77.py', 'verificar')
        if et == 'sintetico': cola([('sintetico_ctx.py', b, s) for b in SIN for s in (88101, 88102, 88103)], 3, 0, {}); paso('decidir_sintetico_ctx.py')
        if et in ('btc2', 'btc5'):
            es_si(OS + '/DECISION.json', 'AVANZA_A_BTC'); et == 'btc5' and es_si(O + '/EVALUACION_cribado.json', 'AMPLIA_A_5_SEMILLAS'); panel(); prev = {b: 1800. if 'CTX' in b else 600. for b in BTC}
            for b in BTC if et == 'btc5' else (): prev[b] = max(json.load(open(f'{O}/{b}_s{s}/FIN.json'))['segundos'] for s in S5[:2])
            cola([('entrenar_ctx.py', b, s) for s in (S5[:2] if et == 'btc2' else S5[2:]) for b in BTC], 2, 45, prev)
            if et == 'btc2': panel(); paso('evaluar_ctx.py', 'cribado')
        if et == 'final': es_si(O + '/EVALUACION_cribado.json', 'AMPLIA_A_5_SEMILLAS'); panel(); paso('evaluar_ctx.py', 'final')
        nota('ETAPA_COMPLETA', et)
    finally: os.rmdir(LOCK)
