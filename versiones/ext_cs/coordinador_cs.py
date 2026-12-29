"""Unica entrada de la campana TS-LIF-CTX-S. Uso: python -B -X utf8 coordinador_cs.py
Espera a que se cierre la cadena de A1R (sin tocarla) y encadena: sintetico -> BTC 2 semillas -> cribado -> BTC 5 semillas -> evaluacion final. Se detiene en la primera regla que no se cumpla.
Hasta 3 procesos a la vez, 4 hilos cada uno, nunca con otro entrenamiento del proyecto. Reanudable: valida lo ya terminado y continua cada corrida desde su checkpoint (resultado identico bit a bit, comprobado).
Cada corrida admite 3 lanzamientos como maximo, contados en disco, y solo se repite tras un corte externo (codigos de cierre de Windows, o proceso desaparecido con el coordinador, sin Traceback ni ABORTA).
Bloqueo huerfano tras un apagado: comprobar que no hay ningun python con coordinador_cs, entrenar_cs ni sintetico_cs, borrar out/ext_cs/COORDINADOR.lock y volver a lanzar.
Codigos: 0 completa; 7 una regla no se cumple (resultado cientifico); 3 fallo tecnico; 4 sello o panel; 6 STOP_ALL; 1 ya hay otro coordinador."""
import sys, os, time, subprocess
sys.path[:0] = ['C:/tscmp/ext_cs']
import comun_cs as K
A, O, OS = 'C:/tscmp/ext_cs/', K.O, K.OS; PY = ['C:/venvs/tialifms/Scripts/python.exe', '-B', '-X', 'utf8', '-W', 'ignore']; LOCK, INT = O + '/COORDINADOR.lock', O + '/lanzamientos.json'; CORTE = (0xC000013A, 0x40010004)
BR, A1R, CAD = ('CS', 'CS-R', 'CS-B'), [f'C:/tscmp/out/ext_r77_pg1/A1R_s{s}/FIN.json' for s in K.S5], 'C:/tscmp/out/CADENA_FOCO_AN.lock'


def nota(*s):
    t = time.strftime('%d/%m_%H:%M:%S ') + ' '.join(map(str, s)); print(t, flush=True); open(O + '/jobs.log', 'a', encoding='utf-8').write(t + '\n')
def contar(patron, nombre):
    """Procesos en marcha; None si Windows no responde (se trata como ocupado)."""
    q = f"$ErrorActionPreference='Stop'; @(Get-CimInstance Win32_Process -ErrorAction Stop | ? {{ $_.Name -like '{nombre}*' -and $_.CommandLine -match '{patron}' }}).Count"
    try: return int(subprocess.run(['powershell', '-NoProfile', '-Command', q], capture_output=True, text=True, check=True, timeout=120).stdout.strip())
    except Exception as e: nota('DETECCION_FALLA', repr(e)[:120]); return None
def alto():
    if os.path.exists(O + '/STOP_ALL'): nota('STOP_ALL (reanudable)'); sys.exit(6)
def paso(*a):
    alto(); r = subprocess.run(PY + list(a), cwd=A).returncode
    if r: nota('PASO_FALLA', a, r); sys.exit(4 if r == 4 else 3)
def sello(): paso('sellar_cs.py')
def panel(): paso('C:/tscmp/ext_r77_pg1/hash_entrada_r77.py', 'verificar')
def regla(etapa):
    v = K.decision(etapa); nota('REGLA', etapa, v)
    if v is not True: nota('CAMPANA_CERRADA en la etapa', etapa); sys.exit(7)
def fin(t): return f'{OS}/{t[1]}_s{t[2]}.json' if t[0] == 'sintetico_cs.py' else f'{O}/{t[1]}_s{t[2]}/FIN.json'
def valida(t): return (K.validar_sintetico if t[0] == 'sintetico_cs.py' else K.validar_btc)(t[1], t[2])


def esperar():
    """Tres comprobaciones seguidas sin entrenamientos y con la cadena de A1R cerrada. Si su bloqueo quedo huerfano (sin proceso durante 10 minutos), se anota y se sigue: A1R es otra campana y se puede retomar despues."""
    nota('ESPERA a que se cierre la cadena de A1R'); libres = huerfano = 0
    while libres < 3:
        alto(); ent = contar('entrenar_|todos_los_dias|sintetico_', 'python'); cad = contar('cadena_foco_an', 'bash'); quieto = ent == 0 and cad == 0; cerrada = not os.path.exists(CAD)
        huerfano = huerfano + 1 if quieto and not cerrada else 0; libres = libres + 1 if quieto and (cerrada or huerfano >= 10) else 0; libres < 3 and time.sleep(60 if not libres else 20)
    n = sum(map(os.path.exists, A1R)); nota('A1R', n, 'de 5 semillas', '' if n == 5 else 'INCOMPLETA: queda pendiente', '| bloqueo huerfano' if os.path.exists(CAD) else '')


def cola(tareas, escalon):
    """L guarda en disco, por corrida, el numero de lanzamientos y el estado del ultimo: EN_MARCHA, TERMINADA, CORTE_EXTERNO, DETENIDA o FALLO_TECNICO (este ultimo impide relanzar, tambien tras reiniciar)."""
    for t in tareas: os.path.exists(fin(t)) and valida(t)
    clave = lambda t: f'{t[1]}_s{t[2]}'; reg = lambda k: f'{O}/log_{k}_i{L[k]["n"]}.txt'; pend, viv, ini, ult = [t for t in tareas if not os.path.exists(fin(t))], {}, {}, 0; nota('COLA', len(pend), 'de', len(tareas)); L = K.leer(INT) if os.path.exists(INT) else {}
    def estado(k, e): L[k]['estado'] = e; K.guardar(INT, L)
    def propio(k): x = open(reg(k), encoding='utf-8', errors='replace').read(); return 'Traceback' in x or 'ABORTA' in x
    def fallo(k, *s): estado(k, 'FALLO_TECNICO'); nota('FALLO_TECNICO', k, *s); sys.exit(3)
    for t in pend:                                                                       # tras reiniciar: un intento a medias solo se repite si su registro no muestra un fallo propio
        k = clave(t)
        if k in L and (L[k]['estado'] == 'FALLO_TECNICO' or propio(k)): fallo(k, 'en un intento anterior: no se relanza solo')
    try:
        while pend or viv:
            for p in [p for p in viv if p.poll() is not None]:
                t = viv.pop(p); k = clave(t); c = p.returncode; nota('FIN' if c == 0 else f'SALIDA({c})', *t[1:], f'{(time.time() - ini[t])/60:.1f} min')
                if c == 0 and os.path.exists(fin(t)): valida(t); estado(k, 'TERMINADA')
                elif c == 6: estado(k, 'DETENIDA')
                elif c in CORTE and not propio(k): estado(k, 'CORTE_EXTERNO'); nota('CORTE_EXTERNO', k, c); pend.insert(0, t)
                else: fallo(k, 'codigo', c)
            if os.path.exists(O + '/STOP_ALL'): pend = []
            if pend and len(viv) < 3 and time.time() - ult >= escalon:
                t = pend.pop(0); k = clave(t); L.setdefault(k, {'n': 0, 'estado': ''})
                if L[k]['n'] >= 3: fallo(k, 'tres lanzamientos agotados')
                L[k]['n'] += 1; estado(k, 'EN_MARCHA'); ult = ini[t] = time.time(); viv[subprocess.Popen(PY + [A + t[0], t[1], str(t[2])], cwd=A, stdout=open(reg(k), 'w', encoding='utf-8'), stderr=subprocess.STDOUT)] = t; nota('INICIO', *t[1:], 'lanzamiento', L[k]['n'])
            time.sleep(2)
    finally:                                                                             # si algo falla, no quedan hijos sueltos al liberar el bloqueo
        for p, t in viv.items(): subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True); p.wait(); estado(clave(t), 'CORTE_EXTERNO'); nota('PARADO por el coordinador', *t[1:])
    alto()
    if any(not os.path.exists(fin(t)) for t in tareas): nota('FALLO_TECNICO faltan corridas'); sys.exit(3)


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True); os.makedirs(OS, exist_ok=True)
    try: os.mkdir(LOCK)
    except FileExistsError: print('YA_HAY_COORDINADOR'); sys.exit(1)
    try:
        sello(); esperar(); sello(); nota('ETAPA sintetico'); cola([('sintetico_cs.py', b, s) for b in ('CS', 'CS-R') for s in K.SIN], 0)
        if not os.path.exists(OS + '/DECISION.json'): paso('decidir_sintetico_cs.py')
        regla('sintetico'); panel(); nota('ETAPA btc2'); cola([('entrenar_cs.py', b, s) for s in K.S5[:2] for b in BR], 60); panel()
        if not os.path.exists(O + '/EVALUACION_cribado.json'): paso('evaluar_cs.py', 'cribado')
        regla('cribado'); sello(); nota('ETAPA btc5'); cola([('entrenar_cs.py', b, s) for s in K.S5[2:] for b in BR], 60); panel()
        if not os.path.exists(O + '/EVALUACION_final.json'): paso('evaluar_cs.py', 'final')
        nota('CAMPANA_COMPLETA | ES_CANDIDATA', K.decision('final'))
    except AssertionError as e: nota('FALLO_TECNICO resultado incompatible', e); sys.exit(3)
    finally: os.rmdir(LOCK)
