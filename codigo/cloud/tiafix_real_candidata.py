"""P2 de revisión r326 (NO ejecutar antes de que revisión congele la candidata y apruebe este código: P2_APROBADO=1): la candidata congelada en BTC REAL
a 1 min con libro, frente a MS y su MS_SIN pareada ENTRENADOS EN ESTA PC (líneas base locales, r326), con las MISMAS semillas, conjuntos (C, D),
bloques (b3, b4), filas, etiquetas y protocolo de tiafix_real.entrenar (sin tocarlo).
- Variantes: <BASE|ULT|ULT_MAGG>[+<CQ|J|K|Hp>][_E<n>] (r330: «preparar constructora/rutas del ganador»):
  BASE = tiafix_real tal cual; ULT = pérdida en la última posición; ULT_MAGG = ULT + log(1 + |x|) estandarizado (tiafix_mejora2.con_magnitud_general);
  +CQ = cabeza de consulta constante (tiafix_cq.hacer_red_cq, E4); +J/+K/+Hp = constructoras de tiafix_planb (tiafix_planb_correr.instalar);
  _E<n> = tope de n épocas (paciencia 3 y criterio de parada sin cambios). Ejemplos: 'ULT_MAGG_E24' (E3), 'ULT_MAGG+CQ_E24' (E4), 'BASE_E24'.
- MS_SIN pareado: +CQ, +J y +K no tocan nada fuera de la atención, así que usan el MS_SIN de su base (variante_sin); +Hp cambia la entrada y
  tiene el suyo.
- Tiempos medidos en esta PC con 10 procesos (2026-10-21): MS ≈ 8 min de arranque + 6,3 min/época + ≈ 35 min de lecturas finales; MS_SIN ≈ 6 +
  2,6 min/época. La estimación usa el TOPE de épocas. No es un peor caso verificado para todas las arquitecturas (r330): se registra cualquier
  exceso.
- Cola de VARIAS noches (r330 E2): reanudable con receta congelada. Una tarea se omite SOLO si su resultado se VALIDA (npz, pesos, cobertura
  exacta del bloque, finitud, épocas ≤ tope y metadatos _meta.json que coinciden). Un resultado inválido se aparta (se renombra, no se borra) y
  se repite. Los fallos se registran en real_candidata/logs/fallos.log. Solo se lanza si inicio + MARGEN × estimación ≤ HORA_LIMITE, con como
  máximo diez procesos en la PC (ocupados) y RAM ≤ 24 GB.
- Manifiesto congelado (r331): MANIFIESTO_P2.json con la receta (variantes, semillas, conjuntos, bloques, tiempos, topes), el sha256 de TODO el
  código del repo que cargan las constructoras y el preprocesamiento, y el de los datos (paneles, ind62, GA_real y los npz por día) y entradas
  de la evaluación (líneas base locales y rivales). Antes de omitir, entrenar o evaluar se comprueba; una diferencia DETIENE la cola. Cada
  artefacto guarda en _meta.json el sha del manifiesto y los sha256 de su npz y sus pesos; validar() además carga los pesos en modo estricto con
  su constructora. La cola controla la RAM (≤ 24 GB con el nuevo proceso) y no empieza D hasta validar C completo.
Uso: python tiafix_real_candidata.py congelar <variante,variante>   (escribe el manifiesto; una sola vez)
     python tiafix_real_candidata.py entrenar <variante> <C|D> <bb> <semilla> <MS|MS_SIN>
     python tiafix_real_candidata.py cola <variante,variante> <N> [HORA_LIMITE=05:15] [BRAZOS=MS,MS_SIN] [MARGEN=1.25] [CONJUNTOS=C,D]
     python tiafix_real_candidata.py plan <variante,variante> [BRAZOS=MS,MS_SIN]   (no lanza nada: orden, estimación, validación, ocupados)"""
import hashlib, json, os, subprocess, sys, time
from datetime import datetime, timedelta
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
from rutas import RAIZ

SAL = RAIZ + '/logs_cloud/tiafix/real_candidata'; SEMILLAS = (20261101, 20262101, 20263101); CONJ = ('C', 'D'); BLOQUES = (3, 4)
TIEMPO = {'MS': (8 + 35, 6.3), 'MS_SIN': (6, 2.6)}                                                  # (minutos fijos, minutos por época), medidos aquí
TOPE_GLOBAL = 10                                                                                  # procesos de trabajo en toda la PC (r326, r328b D3)
ARQ_SIN_PROPIO = {'Hp'}
MANIFIESTO = os.path.join(SAL, 'MANIFIESTO_P2.json'); RAM_MAX_GB, RAM_NUEVO_GB = 24.0, 0.7
H1 = RAIZ + '/logs_cloud/h1min'


def _datos():
    fs = [f'{H1}/panel_C.npz', f'{H1}/panel_D.npz', f'{H1}/ind62_1m.npz', f'{H1}/GA_real.json']
    for d in (RAIZ + '/logs_cloud/hl2h/BTCUSDT', f'{H1}/BTCUSDT_impares'): fs += sorted(os.path.join(d, x) for x in os.listdir(d) if x.endswith('.npz'))
    return fs


def _evaluacion():
    fs = sorted(os.path.join(RAIZ, 'logs_cloud/tiafix/real_local', x) for x in os.listdir(RAIZ + '/logs_cloud/tiafix/real_local') if x.endswith('.npz'))
    for c in CONJ:
        for d in (f'{H1}/modelos_{c}_F1', f'{H1}/modelos_{c}_F1_ventana'): fs += [os.path.join(d, m + '.npz') for m in ('ExtraTrees', 'ExtraTrees3', 'LOGIT_C')]
    return fs


def _codigo():
    """Todos los .py del repo que quedan cargados al importar las constructoras, el preprocesamiento y el evaluador."""
    import importlib
    for m in ('tialif_2h', 'h1min_tia', 'h1min_panel', 'h1min_e20', 'tiafix_real', 'tiafix_mejora', 'tiafix_mejora2', 'tiafix_cq', 'tiafix_planb_correr',
              'tiafix_real_candidata_evaluar', 'bootstrap_semanas', 'escala_causal'): importlib.import_module(m)   # escala_causal: r338 (pe_esc)
    raiz = os.path.normcase(os.path.abspath(os.path.join(RAIZ, 'code')))
    return sorted({os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)
                   and os.path.normcase(os.path.abspath(m.__file__)).startswith(raiz)})


def _rel(f): return os.path.relpath(f, RAIZ).replace(os.sep, '/')


def contenido_manifiesto(variantes):
    import numpy, torch
    return {'receta': {'variantes': variantes.split(','), 'semillas': list(SEMILLAS), 'conjuntos': list(CONJ), 'bloques': list(BLOQUES), 'tiempo_min': TIEMPO,
                       'tope_global': TOPE_GLOBAL, 'ram_max_gb': RAM_MAX_GB, 'orden': 'C completo y validado antes que D',
                       'python': sys.version.split()[0], 'numpy': numpy.__version__, 'torch': torch.__version__},
            'codigo': {_rel(f): _sha(f) for f in _codigo()}, 'datos': {_rel(f): _sha(f) for f in _datos()},
            'evaluacion': {_rel(f): _sha(f) for f in _evaluacion() if os.path.exists(f)}}


def congelar(variantes):
    if os.path.exists(MANIFIESTO): raise SystemExit(f'ya existe {MANIFIESTO}: el manifiesto no se reescribe')
    for v in variantes.split(','): partir(v)
    os.makedirs(SAL, exist_ok=True); json.dump(contenido_manifiesto(variantes), open(MANIFIESTO + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.replace(MANIFIESTO + '.tmp', MANIFIESTO); print('MANIFIESTO_CONGELADO', _sha(MANIFIESTO), flush=True)


def comprobar_manifiesto(partes=('codigo', 'datos')):
    """Lista de diferencias entre el manifiesto congelado y el estado actual (vacía = compatible)."""
    if not os.path.exists(MANIFIESTO): return ['no hay manifiesto congelado']
    m = json.load(open(MANIFIESTO, encoding='utf-8'))
    act = {'codigo': lambda: {_rel(f): _sha(f) for f in _codigo()}, 'datos': lambda: {_rel(f): _sha(f) for f in _datos()},
           'evaluacion': lambda: {_rel(f): _sha(f) for f in _evaluacion() if os.path.exists(f)}}
    dif = []
    import numpy, torch
    for k, v in (
        ('python', sys.version.split()[0]),
        ('numpy', numpy.__version__),
        ('torch', torch.__version__),
    ):
        if m['receta'].get(k) != v:
            dif.append(f'entorno: {k}')
    for k in partes:
        a = act[k]()
        for f in sorted(set(m[k]) | set(a)):
            if m[k].get(f) != a.get(f): dif.append(f'{k}: {f}')
    return dif


def exigir_manifiesto(variante=None, partes=('codigo', 'datos')):
    dif = comprobar_manifiesto(partes)
    if dif: raise SystemExit('INCOMPATIBLE CON EL MANIFIESTO (se detiene): ' + '; '.join(dif[:10]))
    if variante is not None:
        rec = json.load(open(MANIFIESTO, encoding='utf-8'))['receta']['variantes']
        if variante not in rec + [variante_sin(v) for v in rec]: raise SystemExit(f'{variante} no está en la receta congelada')


def partir(variante):
    """'ULT_MAGG+K_E24' → ('ULT_MAGG', 'K', 24); 'BASE' → ('BASE', None, 8)."""
    resto, _, ep = variante.partition('_E'); base, _, arq = resto.partition('+')
    if base not in ('BASE', 'ULT', 'ULT_MAGG') or arq not in ('', 'CQ', 'J', 'K', 'Hp'): raise ValueError(variante)
    return base, (arq or None), (int(ep) if ep else 8)


def variante_sin(variante):
    base, arq, ep = partir(variante)
    return variante if (arq is None or arq in ARQ_SIN_PROPIO) else base + (f'_E{ep}' if ep != 8 else '')


def est(variante, brazo):
    fijo, por_ep = TIEMPO[brazo]; return fijo + por_ep * partir(variante)[2]


def ocupados():
    """Procesos de trabajo vivos en la PC (revisión r328b D3: contar TODOS los entrenamientos, también `plantado`/`real`, rivales y análisis):
    procesos python cuya línea de órdenes ejecuta un script de <repo>/code/, salvo las colas y `plan`; el lanzador del entorno virtual duplica
    cada proceso, así que solo se cuenta el que no tiene como padre a otro de ellos. Si PowerShell falla, la excepción detiene la cola (check=True)."""
    ps = ("$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | ForEach-Object { '{0}|{1}|{2}' -f $_.ProcessId, $_.ParentProcessId, "
          "(($_.CommandLine -match 'TS-LIF.code.') -and ($_.CommandLine -notmatch '(cola_[a-z0-9_]+.py| cola | plan )')) }")
    r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True, check=True).stdout.split()
    filas = [x.split('|') for x in r if x.count('|') == 2]; ent = {f[0] for f in filas if f[2] == 'True'}
    return sum(1 for f in filas if f[0] in ent and f[1] not in ent)


def fichero(variante, conj, bb, brazo, semilla): return os.path.join(SAL, f'{variante}_{conj}_b{bb}_{brazo}_{semilla}.npz')


def _sha(f): return hashlib.sha256(open(f, 'rb').read()).hexdigest()


def metadatos(variante, conj, bb, semilla, brazo):
    base, arq, ep = partir(variante)
    git = subprocess.run(['git', '-C', RAIZ, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    return {'variante': variante, 'base': base, 'arq': arq, 'epocas_tope': ep, 'conjunto': conj, 'bloque': int(bb), 'semilla': int(semilla), 'brazo': brazo,
            'git': git, 'manifiesto_sha': _sha(MANIFIESTO) if os.path.exists(MANIFIESTO) else None}


def validar(variante, conj, bb, semilla, brazo):
    """(ok, motivo). Comprueba npz, pesos, metadatos, cobertura exacta del bloque, finitud y épocas ≤ tope."""
    import numpy as np
    f = fichero(variante, conj, bb, brazo, semilla); fp, fm = f[:-4] + '_pesos.pt', f[:-4] + '_meta.json'
    for x in (f, fp, fm):
        if not os.path.exists(x): return False, f'falta {os.path.basename(x)}'
    try:
        z = np.load(f); m = json.load(open(fm, encoding='utf-8')); hist = json.loads(str(z['hist']))
        bloque = np.load(os.path.join(RAIZ, 'logs_cloud', 'h1min', f'panel_{conj}.npz'))['bloque']
    except Exception as e:
        return False, f'no se puede leer: {e!r}'
    esp = {'variante': variante, 'conjunto': conj, 'bloque': int(bb), 'semilla': int(semilla), 'brazo': brazo, 'epocas_tope': partir(variante)[2]}
    if any(m.get(k) != v for k, v in esp.items()): return False, 'metadatos distintos'
    if not np.array_equal(np.sort(z['ev_filas']), np.flatnonzero(bloque == int(bb))) or len(z['pe']) != len(z['ev_filas']): return False, 'cobertura'
    if not np.isfinite(z['pe']).all(): return False, 'predicciones no finitas'
    if not 1 <= len(hist) <= partir(variante)[2]: return False, f'épocas {len(hist)} fuera de 1..tope'
    if not os.path.exists(MANIFIESTO) or m.get('manifiesto_sha') != _sha(MANIFIESTO): return False, 'manifiesto distinto o ausente'
    if m.get('sha256_npz') != _sha(f) or m.get('sha256_pesos') != _sha(fp): return False, 'integridad (sha256 de npz o pesos)'
    try:
        import torch
        C = 32 if partir(variante)[0] == 'ULT_MAGG' else 16
        construir(variante, brazo, C).load_state_dict(torch.load(fp, weights_only=True), strict=True)
    except Exception as e:
        return False, f'carga estricta de pesos: {e!r}'[:200]
    return True, 'ok'


def construir(variante, brazo, C):
    """La red de esa variante y brazo, con la misma constructora que usa entrenar() (para la carga estricta de pesos)."""
    import tiafix_real as TR
    base, arq, _ = partir(variante)
    if arq == 'CQ':
        import tiafix_cq as CQ; return CQ.hacer_red_cq(brazo, C)
    if arq in ('J', 'K', 'Hp'):
        import tiafix_planb_correr as PC; return PC.CONSTR[arq](brazo, C)
    return TR.hacer_red(brazo, C)


def entrenar(variante, conj, bb, semilla, brazo):
    import tialif_2h as T2                                                                       # importa recursos antes que numpy
    import h1min_tia as HT, tiafix_real as TR, tiafix_mejora as MJ, tiafix_mejora2 as M2
    os.makedirs(SAL, exist_ok=True); fin = fichero(variante, conj, int(bb), brazo, int(semilla)); tmp = fin[:-4] + '_tmp.npz'
    exigir_manifiesto(variante)
    if os.path.exists(fin):
        ok, motivo = validar(variante, conj, int(bb), int(semilla), brazo)
        if ok: print('ya existe y es válido', fin, flush=True); return
        raise SystemExit(f'existe un resultado INVÁLIDO ({motivo}): lo aparta la cola, no entrenar()')
    base, arq, epocas = partir(variante)
    if brazo == 'MS_SIN' and variante_sin(variante) != variante: raise SystemExit(f'{variante} usa el MS_SIN de {variante_sin(variante)}')
    if base in ('ULT', 'ULT_MAGG'): HT.perdida_mascara = MJ.solo_ultima
    if base == 'ULT_MAGG': HT.datos = M2.con_magnitud_general(HT.datos)
    if arq == 'CQ':
        import tiafix_cq as CQ; TR.hacer_red = CQ.hacer_red_cq
    elif arq in ('J', 'K', 'Hp'):
        import tiafix_planb_correr as PC; PC.instalar(arq)
    HT.MAX_EP_MIN = epocas; print('CANDIDATA', variante, 'base', base, 'arq', arq, 'epocas', epocas, conj, bb, semilla, brazo, flush=True)
    meta = metadatos(variante, conj, bb, semilla, brazo); TR.GUARDAR_EPOCAS = tmp[:-4]; TR.entrenar(conj, int(bb), int(semilla), brazo, tmp)
    instrumentar(tmp, conj, int(bb), brazo)                                                       # r338: épocas (INST/SWA) y pe_esc (ESC secundario)
    for k in range(HT.MAX_EP_MIN):
        if os.path.exists(f'{tmp[:-4]}_ep{k}.pt'): os.replace(f'{tmp[:-4]}_ep{k}.pt', f'{fin[:-4]}_pesos_ep{k}.pt')
    os.replace(tmp[:-4] + '_pesos.pt', fin[:-4] + '_pesos.pt'); os.replace(tmp, fin)
    meta.update({'sha256_npz': _sha(fin), 'sha256_pesos': _sha(fin[:-4] + '_pesos.pt')})                # el meta se escribe el ÚLTIMO: marca de completo
    json.dump(meta, open(fin[:-4] + '_meta.json.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(fin[:-4] + '_meta.json.tmp', fin[:-4] + '_meta.json')
    print('FIN_CANDIDATA', os.path.basename(fin), flush=True)


def instrumentar(tmp, conj, bb, brazo):
    """r338 §6: conserva solo las épocas mejor, mejor − 1 y mejor − 2 (las demás se borran). r338 §2: ESC (escala_causal, K = 14, 'escala', factores
    float64) sobre las 16 columnas ORIGINALES del bloque evaluado (MAGG intacto) → 'pe_esc' en el npz, con la red de la mejor época."""
    import numpy as np, torch, h1min_tia as HT, tiafix_real as TR, escala_causal as ESC
    z = dict(np.load(tmp)); hist = json.loads(str(z['hist'])); vals = [h['loss_val_ultima'] for h in hist]; mejor = int(np.argmin(vals))
    for k in range(len(hist)):
        if k not in (mejor, mejor - 1, mejor - 2) and os.path.exists(f'{tmp[:-4]}_ep{k}.pt'): os.remove(f'{tmp[:-4]}_ep{k}.pt')
    G, Y, M, pos, bloque, y = HT.datos(conj, 'F1', bb); ev = pos[np.flatnonzero(bloque == bb)]
    assert np.array_equal(np.flatnonzero(bloque == bb), z['ev_filas']), 'filas de evaluación distintas'
    G2 = ESC.aplicar_rejilla(G, pos, bloque, bb, ESC.K_DEF, ESC.MODO_DEF, cols=range(16))
    red = TR.hacer_red(brazo, G.shape[1]); red.load_state_dict(torch.load(tmp[:-4] + '_pesos.pt')); red.eval()
    with torch.no_grad():
        pe0 = torch.sigmoid(torch.cat([red(HT.ventanas_min(G, ev[j:j + 256])) for j in range(0, len(ev), 256)])).numpy()
        assert float(np.abs(pe0 - z['pe']).max()) < 1e-5, 'la red recargada no reproduce pe'
        pe_esc = torch.sigmoid(torch.cat([red(HT.ventanas_min(G2, ev[j:j + 256])) for j in range(0, len(ev), 256)])).numpy()
    z.update({'pe_esc': pe_esc, 'esc': json.dumps({'K': ESC.K_DEF, 'modo': ESC.MODO_DEF, 'columnas': 16}), 'epocas_guardadas': np.array([k for k in (mejor - 2, mejor - 1, mejor) if k >= 0])})
    np.savez(tmp, **z); print('INSTRUMENTADO', os.path.basename(tmp), 'mejor época', mejor, 'pe_esc', pe_esc.shape, flush=True)


def tareas_de(variantes, brazos, conjuntos):
    """Orden: brazo (MS antes que MS_SIN), variante, semilla, conjunto, bloque; MS_SIN compartidos una sola vez (variante_sin)."""
    out = []
    for br in brazos.split(','):
        for v in variantes.split(','):
            vv = v if br == 'MS' else variante_sin(v)
            for s in SEMILLAS:
                for c in conjuntos.split(','):
                    for b in BLOQUES:
                        t = (vv, c, b, s, br)
                        if t not in out: out.append(t)
    return out


def limite_explicito(texto):
    """revisión r338 I2 (textual): «fecha límite explícita; vencida, detener; nunca trasladar automáticamente a mañana». `texto` = 'AAAA-MM-DD HH:MM'
    (hora local). Si ya pasó, la cola se detiene sin lanzar nada."""
    lim = datetime.strptime(texto, '%Y-%m-%d %H:%M')
    if datetime.now() >= lim: raise SystemExit(f'LIMITE_VENCIDO {lim}: no se lanza nada')
    return lim


def cola(variantes, n, limite, brazos='MS,MS_SIN', margen='1.25', conjuntos='C,D'):
    py = sys.executable; lim = limite_explicito(limite)                                         # r338 I2: fecha límite explícita
    log_dir = os.path.join(SAL, 'logs'); os.makedirs(log_dir, exist_ok=True); fallos = open(os.path.join(log_dir, 'fallos.log'), 'a', encoding='utf-8')
    exigir_manifiesto(); [exigir_manifiesto(v) for v in variantes.split(',')]; tareas = []
    for t in tareas_de(variantes, brazos, conjuntos):
        ok, motivo = validar(*t[:4], t[4])
        if ok: print('VALIDADA (se omite)', t, flush=True); continue
        f = fichero(t[0], t[1], t[2], t[4], t[3])
        if os.path.exists(f):                                                                     # resultado inválido: se aparta y se repite
            sello = datetime.now().strftime('%Y%m%d%H%M')
            for x in (f, f[:-4] + '_pesos.pt', f[:-4] + '_meta.json'):
                if os.path.exists(x): os.replace(x, x + f'.invalido_{sello}')
            fallos.write(f'{datetime.now():%Y-%m-%d %H:%M} INVALIDO {t} {motivo}\n'); fallos.flush(); print('INVALIDO (se repite)', t, motivo, flush=True)
        tareas.append(t)
    vivos = {}
    print('COLA', len(tareas), 'tareas, hasta', n, 'procesos propios y', TOPE_GLOBAL, 'en la PC, limite', lim, flush=True)
    vf = ','.join(json.load(open(MANIFIESTO, encoding='utf-8'))['receta']['variantes'])          # r332: la barrera C/D es la campaña congelada completa
    while tareas or vivos:
        if tareas and datetime.now() >= lim:                                                     # r332: no esperar indefinidamente
            print('PENDIENTES_PARA_OTRA_NOCHE', tareas, flush=True)
            tareas.clear()
        for t, p in list(vivos.items()):
            if p.poll() is not None:
                del vivos[t]
                if p.returncode != 0: fallos.write(f'{datetime.now():%Y-%m-%d %H:%M} FALLO {t} codigo {p.returncode}\n'); fallos.flush(); print('FALLO', t, p.returncode, flush=True)
                else:
                    ok, motivo = validar(*t[:4], t[4]); print('TERMINADA', t, 'valida' if ok else f'NO VALIDA ({motivo})', datetime.now().strftime('%H:%M'), flush=True)
                    if not ok: fallos.write(f'{datetime.now():%Y-%m-%d %H:%M} INVALIDO_RETORNO_0 {t} {motivo}\n'); fallos.flush()
        while tareas and len(vivos) < int(n) and ocupados() < TOPE_GLOBAL and ram_ok():
            sig = next((x for x in tareas if x[1] == 'C' or c_completo(vf, 'MS,MS_SIN')), None)        # D solo con C completo y validado
            if sig is None: break
            exigir_manifiesto(); tareas.remove(sig); t = sig
            if datetime.now() + timedelta(minutes=est(t[0], t[4]) * float(margen)) > lim: print('NO_LANZADA (limite)', t, flush=True); continue
            log = open(os.path.join(log_dir, '{}_{}_b{}_{}_{}.log'.format(*t[:3], t[4], t[3])), 'w')
            vivos[t] = subprocess.Popen([py, '-X', 'utf8', os.path.abspath(__file__), 'entrenar', *map(str, t)], stdout=log, stderr=subprocess.STDOUT, cwd=RAIZ)
            print('LANZADA', t, datetime.now().strftime('%H:%M'), flush=True); time.sleep(5)        # que el nuevo proceso aparezca antes de recontar
        time.sleep(30)
    print('FIN_COLA', datetime.now().strftime('%H:%M'), flush=True)


def ram_ok():
    """RSS de los procesos python del repo + el nuevo ≤ RAM_MAX_GB (r328b D3) y RAM disponible del sistema ≥ el nuevo + 4 GiB de reserva (r334 H3)."""
    import psutil
    tot = 0
    for p in psutil.process_iter(['name', 'cmdline', 'memory_info']):
        try:
            if (p.info['name'] or '').lower() == 'python.exe' and 'TS-LIF' in ' '.join(p.info['cmdline'] or []) and p.info['memory_info']: tot += p.info['memory_info'].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return (tot / 2**30 + RAM_NUEVO_GB <= RAM_MAX_GB
            and psutil.virtual_memory().available / 2**30
            >= RAM_NUEVO_GB + 4)


def c_completo(variantes, brazos):
    return all(validar(*t[:4], t[4])[0] for t in tareas_de(variantes, brazos, 'C'))


def prueba():
    """Gramática de variantes, MS_SIN compartidos y deduplicación de tareas (sin entrenar)."""
    assert partir('ULT_MAGG+K_E24') == ('ULT_MAGG', 'K', 24) and partir('BASE') == ('BASE', None, 8) and partir('ULT_MAGG_E24') == ('ULT_MAGG', None, 24)
    assert variante_sin('ULT_MAGG+K_E24') == 'ULT_MAGG_E24' and variante_sin('ULT_MAGG+CQ_E24') == 'ULT_MAGG_E24' and variante_sin('ULT_MAGG+Hp_E24') == 'ULT_MAGG+Hp_E24'
    ts = tareas_de('ULT_MAGG+K_E24,ULT_MAGG_E24', 'MS,MS_SIN', 'C')
    assert len([t for t in ts if t[4] == 'MS_SIN']) == 6 and all(t[0] == 'ULT_MAGG_E24' for t in ts if t[4] == 'MS_SIN') and len(ts) == 18
    for mal in ('ULT_MAGG+X_E24', 'OTRA'):
        try: partir(mal); raise AssertionError(mal)
        except ValueError: pass
    print('PRUEBA_REAL_CANDIDATA_OK', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'prueba': prueba(); raise SystemExit
    if a == 'congelar': congelar(sys.argv[2]); raise SystemExit
    if a == 'plan':
        brz = sys.argv[3] if len(sys.argv) > 3 else 'MS,MS_SIN'; print('ocupados ahora', ocupados())
        for t in tareas_de(sys.argv[2], brz, 'C,D'): print(t, 'est', round(est(t[0], t[4])), 'min', validar(*t[:4], t[4])[1])
        raise SystemExit
    if os.environ.get('P2_APROBADO') != '1': raise SystemExit('BLOQUEADO: P2 requiere que revisión congele la candidata y apruebe este código (P2_APROBADO=1)')
    if a == 'entrenar': entrenar(*sys.argv[2:7])
    elif a == 'cola': cola(*sys.argv[2:8])
    else: raise ValueError(a)
