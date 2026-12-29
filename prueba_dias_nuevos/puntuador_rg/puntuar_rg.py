"""Prueba única de RG con los primeros 20 días válidos desde el 25/12/2026 (C:/tscmp/ext_cohorte_rg/PROTOCOLO_COHORTE_RG_23-12.md).

  puntuar_rg.py verificar              huellas de protocolo, código, escalados y pesos, y carga estricta de cada red. No toca datos nuevos.
  puntuar_rg.py cobertura <carpeta>    días que pueden valer, leyendo solo tiempos, `ok` y validez de la etiqueta.
  puntuar_rg.py ensayo [--filas 3000]  recorrido completo con 22 días de 2023 y etiquetas inventadas. No es un resultado. --filas limita las filas de cada día y solo existe en el ensayo.
  puntuar_rg.py abrir <carpeta> [--perdidos 2026-12-28,2027-01-03] [--irrecuperables "Sp 20265022"]
                                       apertura ÚNICA. Hay que declarar los días cuyo archivo se perdió y las corridas decisivas que no se pueden recuperar:
                                       así un olvido al copiar no cambia los días ni deja un contraste sin decisión.

<carpeta> = copia de la carpeta `datos` del grabador, con SHA256_dias.txt. La variable RG_PROCESOS dice cuántos procesos de un hilo se usan (3 si no se indica);
no cambia ningún valor. Solo se muestran y guardan agregados: nunca predicciones ni resultados por día."""
import redes_congeladas as R                                                             # va primero: fija un hilo por proceso
import argparse, collections, datetime as dt, hashlib, json, os, re, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import entradas_rg as E, escribir_huellas as H, reglas_rg as G

SALIDA, ENSAYO = H.AQUI + '/resultado', H.AQUI + '/ensayo'
CORRECCIONES = H.COHORTE + '/CORRECCIONES_RG.txt'                                        # «SHA-256  ruta  motivo»: errores de este programa corregidos después de sellar
PREVIA = ('C:/tscmp/out/cohorte_04-12/RESULTADO.json', 'C:/tscmp/out/cohorte_04-12/SIN_APERTURA.json', H.COHORTE + '/DECLARACION_04-12.md')
PE60_24_11_2023 = 'b5ff9b031180b0676b5df006e71a44084a2d08742edfc5c606db31de2c29f607'   # pe60 con que se entrenó ese día
PROCESOS = int(os.environ.get('RG_PROCESOS', 3))
ahora = lambda: dt.datetime.now(dt.timezone.utc)
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


class Negativa(SystemExit): """El programa no sigue. No se ha gastado la apertura."""


def exigir(condicion, motivo):
    if not condicion: raise Negativa('SE NIEGA: ' + motivo)


def crear(ruta, datos):
    """Escritura atómica que falla si el archivo ya existe (en Windows, os.rename no sobrescribe)."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True); tmp = f'{ruta}.{os.getpid()}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f: json.dump(datos, f, indent=1, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    try: os.rename(tmp, ruta)
    except FileExistsError: os.remove(tmp); raise Negativa(f'SE NIEGA: ya existe {ruta}')


leer = lambda ruta: json.load(open(ruta, encoding='utf-8'))


# ---------------------------------------------------------------- 1. huellas y carga estricta, antes de tocar datos
def leer_huellas():
    """(huellas que bloquean, huellas de solo registro, entorno, correcciones documentadas, corridas que faltaban al sellar)."""
    exigir(os.path.exists(H.HUELLAS), f'falta {H.HUELLAS} (escribir_huellas.py)'); T = open(H.HUELLAS, encoding='utf-8').read(); a, b = T.split(H.SOLO_REGISTRO)
    tabla = lambda t: {f: h for h, f in re.findall(r'(?m)^([0-9a-f]{64})  (.+)$', t)}; X, C = tabla(a), []
    if os.path.exists(CORRECCIONES):
        for l in open(CORRECCIONES, encoding='utf-8').read().splitlines():
            m = re.fullmatch(r'([0-9a-f]{64})  (\S+)  (.{10,})', l); exigir(m and m[2] in X and m[2].startswith(H.AQUI + '/'), f'corrección no válida: {l}'); X[m[2]] = m[1]; C.append({'archivo': m[2], 'motivo': m[3]})
    return X, tabla(b), re.search(r'(?m)^# entorno: (.+)$', a)[1], C, re.findall(r'(?m)^# FALTA (.+?):', a)


def pe60_como_al_entrenar():
    """Los empates de pe60 dependen de la versión de numpy: se rehace un día de desarrollo y se compara con el que recibieron las redes."""
    with np.load('C:/datos_tslif/seg_fase0/2023-11-24.npz') as z: return hashlib.sha256(E.caos_vivo.pe_rapida(z['mid'][:G.SEG_DIA].astype(np.float64), 4, 60).astype(np.float32).tobytes()).hexdigest() == PE60_24_11_2023


def comprobar_corridas(huellas=None):
    """Carga cada corrida. Devuelve {(red, semilla): huella de sus pesos} y {red: {semilla: motivo}} de las que fallan. Sin huellas (ensayo) solo comprueba la carga."""
    bien, mal = {}, collections.defaultdict(dict)
    for n, s in R.CORRIDAS:
        try:
            A = R.archivos(n, s)
            if huellas is not None:
                for f in A: assert f in huellas, 'sin huella anotada'; assert R.sha(f) == huellas[f], 'distinto de su huella: ' + f
            R.cargar(n, s); bien[n, s] = R.sha(A[0]) if A else None
        except Exception as e: mal[n][str(s)] = f'{type(e).__name__}: {e}'
    return bien, dict(mal)


def verificar():
    X, registro, entorno, correcciones, faltaban = leer_huellas(); pesos = {f for k in R.CORRIDAS for f in R.archivos(*k)}
    exigir(entorno == H.entorno(), f'el entorno no es el sellado: {H.entorno()} en vez de {entorno}')
    mal = [f for f, h in X.items() if f not in pesos and not (os.path.exists(f) and R.sha(f) == h)]; exigir(not mal, f'cambiaron o faltan: {mal}')
    exigir(pe60_como_al_entrenar(), 'pe60 no sale como en el entrenamiento'); bien, fallos = comprobar_corridas(X)
    sobran = [f for f in H.modulos_usados() if f not in X]; exigir(not sobran, f'código cargado sin huella: {sobran}')
    return bien, fallos, {'huellas': R.sha(H.HUELLAS), 'entorno': entorno, 'correcciones': correcciones, 'faltaban_al_sellar': faltaban, 'solo_registro_que_cambio': [f for f, h in registro.items() if not (os.path.exists(f) and R.sha(f) == h)]}


# ---------------------------------------------------------------- 2. archivos y días
def estado_archivo(carpeta, dia, anotadas):
    f = E.archivo(carpeta, dia); b = os.path.basename(f)
    if not os.path.exists(f): return {'estado': 'ausente'}
    if b not in anotadas or os.path.exists(f + '-wal') or os.path.exists(f + '-journal'): return {'estado': 'abierto o sin huella anotada'}
    h = R.sha(f); return {'estado': 'correcto' if h == anotadas[b] else 'huella distinta', 'sha256': h}


def estados(carpeta, dias):
    """Si un día se cerró más de una vez, manda su última anotación."""
    f = carpeta + '/SHA256_dias.txt'; L = [l.split() for l in open(f, encoding='utf-8')] if os.path.exists(f) else []; anotadas = {x[1]: x[0] for x in L if len(x) == 2}
    return {d: estado_archivo(carpeta, d, anotadas) for d in dias}


def cobertura(carpeta):
    hoy = str(ahora().date()); D = [d for d in G.dias_posibles() if d < hoy]; n = 0
    for d, e in estados(carpeta, D).items():
        if e['estado'] != 'correcto': log(d, e['estado'].upper()); continue
        T = E.leer_tiempos(E.archivo(carpeta, d), d); f, _ = G.filas_elegibles(T['unico'], T['ok'], np.ones(G.SEG_DIA, bool), T['valido1'], np.ones(G.SEG_DIA)); vale = G.bastan_los_segundos(T['ok']) and len(f) > 0; n += vale
        log(d, int(T['ok'].sum()), 'segundos con ok = 1', 'puede valer' if vale else 'NO VÁLIDO')
    log(f'{n} días pueden valer de {len(D)} terminados; hacen falta {G.N_DIAS} de {len(G.dias_posibles())}. La elegibilidad completa se comprueba solo al abrir.'); return n


def seleccionar(carpeta, dias, archivos, trabajo, recorte=None):
    """Recorre los días en orden y se queda con los primeros N_DIAS que cumplen las dos condiciones. Deja sus entradas en `trabajo` y devuelve etiquetas y conteos."""
    escalas, S = E.cargar_escalas(), {'dias': [], 'y': [], 'g': [], 'cobertura': {}, 'conteos': collections.Counter()}
    for d in dias:
        if len(S['dias']) == G.N_DIAS: S['cobertura'][d] = 'no hizo falta'; continue
        if archivos[d]['estado'] != 'correcto': S['cobertura'][d] = 'perdido: ' + archivos[d]['estado']; continue
        f = E.archivo(carpeta, d); ok = E.leer_tiempos(f, d)['ok']; S['cobertura'][d] = f'{int(ok.sum())} segundos con ok = 1: no válido'
        if not G.bastan_los_segundos(ok): continue
        D = E.leer_dia(f, d); X = E.construir(D, escalas); g, motivos = G.filas_elegibles(D['unico'], D['ok'], X.pop('finito'), D['valido1'], D['d1'])
        if not len(g): S['cobertura'][d] += ' (ninguna fila elegible)'; continue
        if recorte: g = g[np.unique(np.linspace(0, len(g) - 1, recorte).astype(int))]                    # solo en el ensayo
        S['cobertura'][d] = f'{int(ok.sum())} segundos con ok = 1: válido'; S['dias'].append(d); S['g'].append(g); S['y'].append((D['d1'][g] > 0).astype(np.int8)); S['conteos'].update(motivos)
        c = f'{trabajo}/{d}'; os.makedirs(c); [np.save(f'{c}/{k}.npy', v) for k, v in (X | {'g': g, 'tabla': E.tabla(X, D['rejilla'], g)}).items()]
    return S


# ---------------------------------------------------------------- 3. predicciones y contrastes
def predecir_grupo(corridas, carpetas):
    """Puntuaciones de unas corridas, o la excepción de la que falla. Las redes de la tesis son lentas: se reparten por días."""
    P = {}
    with ProcessPoolExecutor(PROCESOS) as grupo:
        F = {(n, s): [grupo.submit(R.trabajo, n, s, h, c) for c in ([[x] for x in carpetas] if R.CATALOGO[n].tipo == 'tesis' else [carpetas])] for (n, s), h in corridas.items()}
        for k, partes in F.items():
            try: P[k] = np.concatenate([q for x in partes for q in x.result()])
            except Exception as e: P[k] = e
    return P


def predecir_todo(corridas, carpetas):
    """{(red, semilla): puntuaciones de todas las filas}, solo en memoria, y las que fallan. Primero lo que decide; después cada red descriptiva por separado, para que un fallo suyo no afecte a nada."""
    P, fallos = {}, collections.defaultdict(dict); decide = [n for n in R.CATALOGO if R.CATALOGO[n].decide]
    for redes in [decide] + [[n] for n in R.CATALOGO if n not in decide]:
        pedir = {k: h for k, h in corridas.items() if k[0] in redes}
        if not pedir: continue
        try: Q = predecir_grupo(pedir, carpetas)
        except Exception as e: Q = dict.fromkeys(pedir, e)
        for (n, s), p in Q.items():
            if isinstance(p, Exception):
                if redes is decide: raise RuntimeError(f'fallo al calcular {n} {s}. El programa se detiene sin resultado y se puede repetir con los mismos archivos') from p
                fallos[n][str(s)] = f'{type(p).__name__}: {p}'
            elif not np.isfinite(p).all(): fallos[n][str(s)] = 'puntuaciones no finitas'
            else: P[n, s] = p
        log('calculadas', ', '.join(redes))
    return P, dict(fallos)


def evaluar(P, y, dia):
    """Medidas y contrastes. Una red a la que le falta una semilla no se mide: no se excluye ni se sustituye nada."""
    W = G.pesos_circulares(G.N_DIAS, G.REPLICAS, G.SEMILLA_REMUESTREO)
    M = {n: [G.medir(y, P[n, s], dia, W) for s in r.semillas] for n, r in R.CATALOGO.items() if all((n, s) in P for s in r.semillas)}
    auc = lambda n: {'media': float(np.mean([a for a, _ in M[n]])), 'por_semilla': {str(s): a for s, (a, _) in zip(R.CATALOGO[n].semillas, M[n])}, 'intervalo_95': G.intervalo(np.mean([r for _, r in M[n]], 0), G.CONFIANZA_DESCRIPTIVA)[0]}
    K = {c.rival: G.contrastar(M, c) for c in G.CONTRASTES}
    return {'contrastes': {f'RG - {n}': k for n, k in K.items()}, 'conclusiones': G.conclusiones(K), 'auc': {n: auc(n) for n in M},
            'descriptivos': {f'RG - {n}': G.diferencia(M['RG'], M[n], G.CONFIANZA_DESCRIPTIVA) for n in M if 'RG' in M and not R.CATALOGO[n].decide}}


def recorrer(carpeta, dias, archivos, corridas, fallos, salida, inventar_etiquetas=False, recorte=None):
    """Días → filas → predicciones → resultado. Las entradas intermedias se borran siempre."""
    t0, trabajo = time.time(), salida + '/trabajo'; shutil.rmtree(trabajo, ignore_errors=True); os.makedirs(trabajo)
    try:
        S = seleccionar(carpeta, dias, archivos, trabajo, recorte); r = {'cobertura': S['cobertura'], 'dias': S['dias']}
        if len(S['dias']) < G.N_DIAS: return r | {'conclusiones': [f'{G.SIN_DECISION}: {len(S["dias"])} días válidos de los {G.N_DIAS} necesarios.']}
        y, dia = np.concatenate(S['y']), np.repeat(np.arange(G.N_DIAS), [len(g) for g in S['g']]); huella = hashlib.sha256(b''.join(d.encode() + g.astype('<i8').tobytes() + v.tobytes() for d, g, v in zip(S['dias'], S['g'], S['y']))).hexdigest()
        sel, f = {'dias': S['dias'], 'filas': len(y), 'sha256_filas': huella}, salida + '/SELECCION.json'
        if os.path.exists(f): exigir(leer(f) == sel, 'las filas no son las del primer intento')
        else: crear(f, sel)
        if inventar_etiquetas: y = np.random.default_rng(1).integers(0, 2, len(y)).astype(np.int8)
        r |= {'conteos': dict(S['conteos']) | {'subidas': int(y.sum()), 'bajadas': int(len(y) - y.sum())}, 'sha256_filas': huella, 'minutos_preparar': round((time.time() - t0)/60, 1)}; log(len(y), 'filas en', len(S['dias']), 'días'); t1 = time.time()
        P, nuevos = predecir_todo({k: h for k, h in corridas.items() if k[0] not in fallos}, [f'{trabajo}/{d}' for d in S['dias']])
        for n, x in nuevos.items(): fallos.setdefault(n, {}).update(x)
        r |= {'minutos_predecir': round((time.time() - t1)/60, 1), 'redes_con_fallo': fallos} | evaluar(P, y, dia)
        return r | {'sha256_predicciones': {R.nombre(*k): hashlib.sha256(p.tobytes()).hexdigest() for k, p in P.items()}}
    finally: shutil.rmtree(trabajo, ignore_errors=True)


def mostrar(r):
    for n, a in sorted(r.get('auc', {}).items(), key=lambda x: -x[1]['media']): print(f"{n:8} AUC {a['media']:.5f}  " + ' '.join(f'{v:.5f}' for v in a['por_semilla'].values()))
    for n, k in (r.get('contrastes', {}) | r.get('descriptivos', {})).items():
        print(f'{n:12}', *([f"{k['media']:+.5f}", f"IC {k['confianza']} %", k['intervalo'] and '[{:+.5f}; {:+.5f}]'.format(*k['intervalo'])] if 'media' in k else []), *([f"a favor {k['a_favor']}/5"] if 'a_favor' in k else []), k.get('decision', ''), k.get('motivo', ''))
    print('\n'.join(r['conclusiones'])); print('\n'.join(f'{d}  {c}' for d, c in r['cobertura'].items()))
    for n, x in r.get('redes_con_fallo', {}).items(): print(f'aviso: {n} no se midió ({len(x)} corridas con fallo)')


# ---------------------------------------------------------------- 4. apertura única y ensayo
def resolucion_previa():
    """La prueba del 04/12 cuenta como resuelta con su resultado, su «sin apertura» o una declaración escrita. Solo se mira que exista: su contenido no se usa."""
    for f in PREVIA:
        if os.path.exists(f):
            t = open(f, encoding='utf-8').read(); bien = 'VEREDICTO' in json.loads(t) if f.endswith('.json') else 'sin decisión' in t.lower()
            exigir(bien, f'{f} no contiene una resolución'); return {'archivo': f, 'sha256': R.sha(f)}
    raise Negativa('SE NIEGA: la prueba del 04/12 no está resuelta. Falta uno de estos archivos: ' + ', '.join(PREVIA))


def fijar(carpeta, perdidos, irrecuperables, fallos, info):
    """Primera vez: anota la huella de cada archivo y lo declarado. Reintento: exige los mismos archivos, las mismas huellas del programa y las mismas declaraciones."""
    f, posibles = SALIDA + '/APERTURA.json', G.dias_posibles(); previo = leer(f) if os.path.exists(f) else None
    if previo and not perdidos and not irrecuperables: perdidos, irrecuperables = previo['perdidos'], previo['irrecuperables']
    malas = {R.nombre(n, int(s)) for n, x in fallos.items() if R.CATALOGO[n].decide for s in x} - set(info['faltaban_al_sellar'])
    exigir(malas == set(irrecuperables), f'corridas decisivas que fallan: {sorted(malas) or "ninguna"}; declaradas irrecuperables: {sorted(irrecuperables) or "ninguna"}. Hay que recuperar la copia idéntica o declararlas con --irrecuperables')
    A = estados(carpeta, posibles); malos = {d: x['estado'] for d, x in A.items() if x['estado'] != 'correcto'}
    exigir(set(malos) == set(perdidos), f'archivos que no se pueden usar: {malos or "ninguno"}; declarados perdidos: {sorted(perdidos) or "ninguno"}. Hay que recuperar la copia idéntica o declararlos con --perdidos')
    fijo = {'archivos': A, 'perdidos': sorted(perdidos), 'irrecuperables': sorted(irrecuperables), 'huellas': info['huellas']}
    if previo: exigir({k: previo[k] for k in fijo} == fijo, 'los archivos, las declaraciones o las huellas no son los del primer intento'); return previo
    crear(f, {'abierto_utc': ahora().isoformat()} | fijo); return leer(f)


def abrir(carpeta, perdidos=(), irrecuperables=()):
    exigir(G.ya_se_puede_abrir(ahora()), f'no se puede abrir antes del {G.APERTURA} 00:00 UTC'); final = SALIDA + '/RESULTADO.json'
    exigir(not os.path.exists(final), 'ya hay un resultado: la apertura es única'); previa = resolucion_previa()
    corridas, fallos, info = verificar(); log(len(corridas), 'corridas verificadas;', sum(map(len, fallos.values())), 'con fallo'); A = fijar(carpeta, perdidos, irrecuperables, fallos, info)
    r = recorrer(carpeta, G.dias_posibles(), A['archivos'], corridas, fallos, SALIDA)
    crear(final, {'prueba': 'RG con 20 días nuevos', 'apertura': A, 'terminado_utc': ahora().isoformat(), 'programa': info, 'prueba_04_12': previa} | r); mostrar(r); log('guardado', final, R.sha(final)); return r


def ensayo(recorte=None):
    """22 días de desarrollo escritos por el propio grabador: uno ausente, uno corto y veinte válidos. Etiquetas inventadas: no informa de ninguna red."""
    import fabricar_dias as F
    import psutil
    c, D = ENSAYO + '/datos', F.dias_desarrollo()[-(G.N_DIAS + 2):]; shutil.rmtree(ENSAYO, ignore_errors=True); os.makedirs(c); t = time.time()
    for i, d in enumerate(D):
        if i != 3: F.escribir_dia(c, d, 70_000 if i == 7 else G.SEG_DIA)
    os.path.exists(x := E.archivo(c, D[3])) and os.remove(x)                              # lo crea el segundo 24:00:00 del día anterior
    log('escritos', len(D) - 1, 'archivos en', round((time.time() - t)/60, 1), 'min'); corridas, fallos = comprobar_corridas(); t = time.time()
    r = recorrer(c, D, estados(c, D), corridas, fallos, ENSAYO, inventar_etiquetas=True, recorte=recorte); mostrar(r)
    r = {'AVISO': 'ENSAYO con días de entrenamiento y etiquetas inventadas. No es un resultado.', 'filas_por_dia': recorte or 'todas', 'procesos': PROCESOS, 'minutos': round((time.time() - t)/60, 1), 'pico_MB_proceso_principal': psutil.Process().memory_info().peak_wset >> 20} | r
    crear(ENSAYO + '/ENSAYO.json', r); shutil.rmtree(c); log('ensayo terminado:', r['minutos'], 'min con', PROCESOS, 'procesos;', r['pico_MB_proceso_principal'], 'MB en el proceso principal')


if __name__ == '__main__':
    if not __debug__: raise SystemExit('no se ejecuta con python -O: quitaría comprobaciones')
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('orden', choices=('verificar', 'cobertura', 'ensayo', 'abrir')); a.add_argument('carpeta', nargs='?'); a.add_argument('--perdidos', default=''); a.add_argument('--irrecuperables', default=''); a.add_argument('--filas', type=int); a = a.parse_args()
    if a.filas and a.orden != 'ensayo': raise SystemExit('--filas solo existe en el ensayo')
    if a.orden in ('cobertura', 'abrir') and not (a.carpeta and os.path.isdir(a.carpeta)): raise SystemExit('falta la carpeta con los archivos del grabador')
    if a.orden == 'verificar':
        b, m, i = verificar(); log(len(b), 'corridas correctas;', 'fallos:', m or 'ninguno', '| solo registro que cambió:', i['solo_registro_que_cambio'] or 'nada')
    elif a.orden == 'cobertura': cobertura(a.carpeta.replace('\\', '/'))
    elif a.orden == 'ensayo': ensayo(a.filas)
    else: abrir(a.carpeta.replace('\\', '/'), *([x.strip() for x in v.split(',') if x.strip()] for v in (a.perdidos, a.irrecuperables)))
