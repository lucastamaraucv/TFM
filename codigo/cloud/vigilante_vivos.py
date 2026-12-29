"""VIGILANTE DE LOS PROCESOS EN VIVO: latido con alerta, recuperación y seguimiento diario de la cobertura del duelo a 1 s (revisión r385, textual:
«Además del aviso, disponer de continuidad eléctrica y de red, latido con alerta, recuperación y seguimiento diario de cobertura conjunta»).
Cada 30 s:
  - procesos: si falta alguno de los de lanzar_vivos.ps1 (forwards, archivador, evaluar_p6, grabador, predictor), ALERTA y vuelve a lanzar
    lanzar_vivos.ps1, que solo arranca los que faltan (hereda PGPASSWORD del entorno con el que se lanzó este vigilante);
  - latido del predictor (C:/datos_tslif/tia1s/predictor_estado.json): sin actualizar > 90 s → ALERTA; > 300 s con el proceso vivo (colgado) →
    parada limpia (predictor_detener) y, si sigue a los 30 s, se termina; la siguiente pasada lo relanza;
  - grabador: última fila de vivo_fut_rasgos_1s (fuente 'vivo') con más de 120 s → ALERTA (el grabador se reconecta solo; si el proceso falta, se
    relanza como los demás).
Cada día a las 00:20 UTC: evaluar_duelo_tres_1s.py (modo cobertura; nunca calcula AUC) y la cobertura conjunta del día UTC anterior en el log;
< 43 200 → ALERTA (ese día no será evaluable).
ALERTA = línea en C:/datos_tslif/logs/vigilante_vivos.log y aviso de Windows en la bandeja (como mucho uno cada 30 min por motivo). No cambia
ninguna configuración del sistema. Latido propio: C:/datos_tslif/logs/vigilante_estado.json.
Uso: lo arranca lanzar_vivos.ps1 (python vigilante_vivos.py); prueba: python vigilante_vivos.py prueba"""
import datetime as dt, json, logging, os, subprocess, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import psutil

PROCESOS = ['forward_gas.py', 'forward_liq.py', 'archivar_g3.py', 'evaluar_p6.py', 'tia1s_grabador.py', 'tia1s_predictor.py']
LATIDO_PRED, DETENER_PRED = 'C:/datos_tslif/tia1s/predictor_estado.json', 'C:/datos_tslif/tia1s/predictor_detener'
LOG, ESTADO = 'C:/datos_tslif/logs/vigilante_vivos.log', 'C:/datos_tslif/logs/vigilante_estado.json'
CADA_S, LATIDO_ALERTA_S, LATIDO_COLGADO_S, GRABADOR_ALERTA_S, AVISO_CADA_S, MIN_CONJUNTAS = 30, 90, 300, 120, 1800, 43_200
log = logging.getLogger('vigilante')


def vivos():
    """Guiones de PROCESOS que tienen un proceso Python vivo."""
    hay = set()
    for p in psutil.process_iter(['name', 'cmdline']):
        try:
            if not (p.info['name'] or '').lower().startswith('python'): continue
            cl = ' '.join(p.info['cmdline'] or [])
            hay |= {g for g in PROCESOS if g in cl}
        except (psutil.NoSuchProcess, psutil.AccessDenied): pass
    return hay


def faltan(hay):
    return [g for g in PROCESOS if g not in hay]


def edad_latido(ruta, ahora_ms):
    try: return (ahora_ms - int(json.load(open(ruta, encoding='utf-8'))['actualizado_ms'])) / 1000.0
    except Exception: return None


def aviso_windows(texto):
    """Globo en la bandeja de Windows, sin bloquear (no instala nada)."""
    ps = ("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; $n.Icon = [System.Drawing.SystemIcons]::Warning; "
          f"$n.Visible = $true; $n.ShowBalloonTip(15000, 'TS-LIF: vigilante', '{texto[:200].replace(chr(39), '')}', 'Warning'); Start-Sleep -Seconds 16; $n.Dispose()")
    try: subprocess.Popen(['powershell', '-NoProfile', '-WindowStyle', 'Hidden', '-Command', ps], creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except Exception as e: log.warning(f'no pude mostrar el aviso de Windows ({e!r})')


class Alertas:
    def __init__(self, avisar=aviso_windows): self.ultimo, self.avisar = {}, avisar

    def __call__(self, motivo, texto, ahora=None):
        ahora = time.time() if ahora is None else ahora
        log.warning(f'ALERTA [{motivo}] {texto}')
        if ahora - self.ultimo.get(motivo, -1e18) >= AVISO_CADA_S: self.ultimo[motivo] = ahora; self.avisar(texto); return True
        return False


def ultima_fila_grabador():
    import psycopg2
    with psycopg2.connect(host='127.0.0.1', user=os.environ.get('PGUSER', 'root'), dbname='btc_cloud', connect_timeout=10) as c, c.cursor() as cu:
        cu.execute("SELECT max(t_ms) FROM btc_cloud.vivo_fut_rasgos_1s WHERE fuente = 'vivo'"); return cu.fetchone()[0]


SALIDA_LANZADOR = 'C:/datos_tslif/logs/vigilante_lanzador.out'


def relanzar():
    """La salida va a un ARCHIVO, no a una tubería: los procesos que arranca el lanzador heredarían la tubería y subprocess esperaría su fin
    (2026-10-25 22:25: el vigilante quedó parado hasta el tope). Se registran las líneas «arrancado» de esta ejecución."""
    ini = os.path.getsize(SALIDA_LANZADOR) if os.path.exists(SALIDA_LANZADOR) else 0
    with open(SALIDA_LANZADOR, 'ab') as fo:
        subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', os.path.join(AQUI, 'lanzar_vivos.ps1')],
                       stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=600)
    with open(SALIDA_LANZADOR, 'rb') as fi:
        fi.seek(ini)
        for l in fi.read().decode('utf-8', 'replace').splitlines():
            if l.startswith('arrancado'): log.info(l)


def cobertura_dia_anterior():
    r = subprocess.run([sys.executable, '-X', 'utf8', os.path.join(AQUI, 'evaluar_duelo_tres_1s.py')], capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=900)
    d = json.load(open(os.path.join(os.path.dirname(os.path.dirname(AQUI)), 'logs_cloud', 'modelos_vivo', 'DUELO_TRES_COBERTURA.json'), encoding='utf-8'))
    ayer = str(dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1))
    en_cohorte = d['dias_enteros_utc'][0][:10] <= ayer                                          # el 25 y el 26 (parcial) no cuentan
    return ayer, d['por_dia'].get(ayer, {}).get('conjuntas', 0), len(d['dias_evaluables']), r.returncode, en_cohorte


def ciclo(al, estado):
    ahora_ms = int(time.time() * 1000); hay = vivos(); f = faltan(hay)
    if f:
        al('procesos', f'faltan {", ".join(f)}: los relanzo'); relanzar()
    e = edad_latido(LATIDO_PRED, ahora_ms)
    if 'tia1s_predictor.py' in hay and e is not None and e > LATIDO_ALERTA_S:
        al('latido_predictor', f'el latido del predictor tiene {e:.0f} s')
        if e > LATIDO_COLGADO_S:
            log.warning('predictor colgado: parada limpia'); open(DETENER_PRED, 'w').close(); time.sleep(30)
            for p in psutil.process_iter(['name', 'cmdline']):
                try:
                    if 'tia1s_predictor.py' in ' '.join(p.info['cmdline'] or []): p.terminate(); log.warning(f'predictor terminado (PID {p.pid})')
                except (psutil.NoSuchProcess, psutil.AccessDenied): pass
    try:
        g = ultima_fila_grabador(); eg = None if g is None else (ahora_ms - int(g)) / 1000.0
        if eg is None or eg > GRABADOR_ALERTA_S: al('grabador', f'la última fila del grabador tiene {eg if eg is None else round(eg)} s')
    except Exception as ex:
        eg = None; al('postgres', f'no pude leer PostgreSQL ({ex!r})')
    estado.update(actualizado_ms=ahora_ms, procesos_vivos=sorted(hay), latido_predictor_s=e, ultima_fila_grabador_s=eg)


def main():
    for h in (sys.stdout, sys.stderr):
        try: h.reconfigure(encoding='utf-8', errors='replace')
        except Exception: pass
    if sys.argv[1:2] == ['prueba']:
        r = prueba(); print(json.dumps(r, ensure_ascii=False)); print('PRUEBA_VIGILANTE_OK' if all(r.values()) else 'PRUEBA_VIGILANTE_FALLA')
        raise SystemExit(0 if all(r.values()) else 1)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', handlers=[logging.FileHandler(LOG, encoding='utf-8'), logging.StreamHandler()])
    if not os.environ.get('PGPASSWORD'): log.warning('sin PGPASSWORD: no podré relanzar ni leer la base')
    al = Alertas(); estado = {'pid': os.getpid(), 'inicio_ms': int(time.time() * 1000)}; dia_cob = None
    log.info('vigilante en marcha')
    while True:
        try:
            ciclo(al, estado)
            u = dt.datetime.now(dt.timezone.utc)
            if (u.hour, u.minute) >= (0, 20) and dia_cob != u.date():                 # una vez al día, tras las 00:20 UTC
                dia_cob = u.date(); ayer, n, nev, rc, en_cohorte = cobertura_dia_anterior()
                log.info(f'cobertura conjunta del duelo el {ayer}: {n} (mínimo {MIN_CONJUNTAS}; {"en" if en_cohorte else "fuera de"} la cohorte); '
                         f'días evaluables hasta ahora: {nev}; código {rc}')
                estado.update(cobertura_ayer={'dia': ayer, 'conjuntas': n, 'dias_evaluables': nev, 'en_cohorte': en_cohorte})
                if en_cohorte and n < MIN_CONJUNTAS: al('cobertura', f'el {ayer} tuvo {n} predicciones conjuntas (< {MIN_CONJUNTAS}): ese día no será evaluable')
            json.dump(estado, open(ESTADO, 'w', encoding='utf-8'), ensure_ascii=False)
        except Exception as ex:
            log.exception(f'error en el ciclo: {ex!r}')
        time.sleep(CADA_S)


def prueba():
    r = {}; avisos = []; al = Alertas(avisar=avisos.append)
    r['alerta_limitada_cada_30_min'] = al('x', 'a', 0) and not al('x', 'b', 100) and al('x', 'c', AVISO_CADA_S) and al('y', 'd', 100) and len(avisos) == 3
    r['faltan'] = faltan({'forward_gas.py', 'tia1s_predictor.py'}) == ['forward_liq.py', 'archivar_g3.py', 'evaluar_p6.py', 'tia1s_grabador.py']
    r['latido_real_legible'] = edad_latido(LATIDO_PRED, int(time.time() * 1000)) is not None
    r['latido_ausente'] = edad_latido('C:/no/existe.json', 0) is None
    r['procesos_vivos_detectados'] = 'tia1s_predictor.py' in vivos()
    return r


if __name__ == '__main__':
    main()
