"""Reglas de la prueba de RG con 20 días nuevos (C:/tscmp/ext_cohorte_rg/PROTOCOLO_COHORTE_RG_23-12.md).
Todo lo que fija el protocolo está en las constantes. El resto son funciones puras: no leen archivos ni conocen ninguna red."""
import datetime as dt
from collections import namedtuple
import numpy as np

# ---------------------------------------------------------------- lo que fija el protocolo
PRIMER_DIA, ULTIMO_DIA = '2026-12-25', '2027-01-15'      # días UTC posibles, los dos inclusive (22)
APERTURA = '2027-01-16'                                  # desde esta medianoche UTC, inclusive
N_DIAS = 20                                              # los primeros válidos, en orden
MIN_SEGUNDOS = 77_760                                    # segundos distintos con ok = 1 (90 % del día)
PASOS = 32                                               # segundos de entrada de cada fila

CONFIANZA, CONFIANZA_DESCRIPTIVA = 97.5, 95.             # percentiles 1,25 y 98,75; descriptivos 2,5 y 97,5
REPLICAS, SEMILLA_REMUESTREO, DIAS_POR_BLOQUE = 10_000, 20270116, 2

Contraste = namedtuple('Contraste', 'rival papel media_minima semillas_a_favor')   # semillas_a_favor = None: no se emparejan
CONTRASTES = (Contraste('S', 'principal', .001, None), Contraste('Sp', 'principal', .001, None),
              Contraste('RG-Sp', 'secundario', .0005, 4), Contraste('RG-S', 'secundario', .001, 4))

SEG_DIA, MS_DIA = 86_400, 86_400_000
CUMPLE, NO_CUMPLE, SIN_DECISION = 'SE CUMPLE', 'NO SE CUMPLE', 'SIN DECISIÓN'


# ---------------------------------------------------------------- fechas (UTC)
def inicio_ms(dia):
    return (dt.date.fromisoformat(dia) - dt.date(1970, 1, 1)).days*MS_DIA


def dias_posibles(primero=PRIMER_DIA, ultimo=ULTIMO_DIA):
    a, b = dt.date.fromisoformat(primero), dt.date.fromisoformat(ultimo)
    return [str(a + dt.timedelta(days=i)) for i in range((b - a).days + 1)]


def ya_se_puede_abrir(ahora_utc):
    return ahora_utc >= dt.datetime.fromisoformat(APERTURA).replace(tzinfo=dt.timezone.utc)


# ---------------------------------------------------------------- filas de un día. Cada vector tiene un valor por segundo del día (86 400)
def ventanas_completas(usable):
    """Verdadero en g si los 32 segundos que acaban en g son utilizables. No sale del día."""
    c = np.r_[0, np.cumsum(usable)]; v = np.zeros(len(usable), bool); v[PASOS - 1:] = c[PASOS:] - c[:-PASOS] == PASOS; return v


def filas_elegibles(unico, ok, finito, valido1, d1):
    """Segundos que puntúan y cuántos se pierden en cada filtro. unico = el segundo existe y está una sola vez."""
    etiqueta = valido1 & np.isfinite(d1); siguiente = np.r_[unico[1:], False]
    f, motivos = unico.copy(), {'segundos': int(unico.sum())}
    for nombre, cumple in (('sin_32_segundos_completos', ventanas_completas(unico & ok & finito)), ('sin_segundo_siguiente', siguiente),
                           ('sin_etiqueta_valida', etiqueta), ('sin_cambio_de_precio', d1 != 0)):
        motivos[nombre] = int((f & ~cumple).sum()); f &= cumple
    motivos['filas'] = int(f.sum()); return np.flatnonzero(f), motivos


def bastan_los_segundos(ok):
    return int(ok.sum()) >= MIN_SEGUNDOS


# ---------------------------------------------------------------- AUC con todas las filas juntas y remuestreo por días
def matriz_pares(y, p, dia, n_dias):
    """U[i, j] = pares (subida del día i, bajada del día j) bien ordenados, con medio acierto por empate. También, subidas y bajadas por día."""
    p = np.asarray(p, np.float64); o = np.argsort(p, kind='stable'); s, d, sube = p[o], np.asarray(dia)[o], np.asarray(y)[o] == 1
    grupo = np.r_[0, np.cumsum(s[1:] != s[:-1])]; U = np.empty((n_dias, n_dias))
    for j in range(n_dias):
        bajadas = np.bincount(grupo, (d == j) & ~sube); por_debajo = np.cumsum(bajadas) - bajadas/2
        U[:, j] = np.bincount(d[sube], por_debajo[grupo[sube]], n_dias)
    return U, np.bincount(d[sube], minlength=n_dias).astype(float), np.bincount(d[~sube], minlength=n_dias).astype(float)


def pesos_circulares(n_dias=N_DIAS, replicas=REPLICAS, semilla=SEMILLA_REMUESTREO):
    """[réplicas, días]: veces que entra cada día. Cada réplica sortea inicios i con reemplazo; cada bloque lleva los días i e (i + 1) mód n_dias."""
    azar, bloques = np.random.default_rng(semilla), n_dias//DIAS_POR_BLOQUE; assert bloques*DIAS_POR_BLOQUE == n_dias
    inicios = np.stack([azar.integers(0, n_dias, bloques) for _ in range(replicas)]); W = np.zeros((replicas, n_dias))
    for k in range(DIAS_POR_BLOQUE): np.add.at(W, (np.arange(replicas)[:, None], (inicios + k) % n_dias), 1)
    return W


def medir(y, p, dia, W):
    """AUC de una corrida y su valor en cada réplica (NaN si la réplica tiene una sola clase)."""
    U, sub, baj = matriz_pares(y, p, dia, W.shape[1]); pares = (W @ sub)*(W @ baj)
    with np.errstate(invalid='ignore', divide='ignore'): r = np.where(pares > 0, ((W @ U)*W).sum(1)/pares, np.nan)
    return (float(U.sum()/(sub.sum()*baj.sum())) if sub.sum() and baj.sum() else float('nan')), r


def intervalo(replicas, confianza):
    """Percentiles centrales con interpolación lineal sobre las réplicas útiles (None si no hay ninguna) y cuántas se descartan."""
    util, q = replicas[np.isfinite(replicas)], (100 - confianza)/2
    return ([float(v) for v in np.percentile(util, [q, 100 - q], method='linear')] if len(util) else None), int(len(replicas) - len(util))


def cumple(media, limite_inferior, a_favor, regla):
    """Igualar el margen cumple; un límite inferior igual a cero, no. Sin redondear."""
    return bool(media >= regla.media_minima and limite_inferior > 0 and (regla.semillas_a_favor is None or a_favor >= regla.semillas_a_favor))


def diferencia(A, B, confianza):
    """A y B = [(auc, réplicas) de cada semilla]. Diferencia entre las medias de las semillas."""
    ic, fuera = intervalo(np.mean([r for _, r in A], 0) - np.mean([r for _, r in B], 0), confianza)
    return {'media': float(np.mean([a for a, _ in A]) - np.mean([b for b, _ in B])), 'confianza': confianza, 'intervalo': ic, 'replicas_descartadas': fuera}


def contrastar(medidas, regla, evaluada='RG'):
    """medidas[red] = [(auc, réplicas)] de sus cinco semillas, en orden. Una red incompleta no está en el diccionario."""
    base = {'papel': regla.papel, 'media_minima': regla.media_minima, 'semillas_a_favor_minimas': regla.semillas_a_favor}
    faltan = [n for n in (evaluada, regla.rival) if n not in medidas]
    if faltan: return base | {'decision': SIN_DECISION, 'motivo': f'falta {" y ".join(faltan)}'}
    A, B = medidas[evaluada], medidas[regla.rival]; r = base | diferencia(A, B, CONFIANZA); a_favor = None
    if regla.semillas_a_favor is not None:
        r['por_semilla'] = [a - b for (a, _), (b, _) in zip(A, B, strict=True)]; r['a_favor'] = a_favor = sum(d > 0 for d in r['por_semilla'])
    if r['intervalo'] is None: return r | {'decision': SIN_DECISION, 'motivo': 'ninguna réplica válida'}
    return r | {'decision': CUMPLE if cumple(r['media'], r['intervalo'][0], a_favor, regla) else NO_CUMPLE}


def conclusiones(contrastes):
    """Las frases que permite el apartado 5 del protocolo. contrastes[rival] = salida de contrastar()."""
    d = {c.rival: contrastes[c.rival]['decision'] for c in CONTRASTES}; nombre = {'S': 'a la base', 'Sp': 'al control'}; F = []
    si = [n for n in ('S', 'Sp') if d[n] == CUMPLE]
    if len(si) == 2: F.append('En 20 días nuevos, RG superó a la base y al control de la tesis, entrenados con la misma información de mercado.')
    else:
        F += [f'Principal frente {nombre[n]} de la tesis: {d[n].lower()}.' for n in ('S', 'Sp')]
        if not si and SIN_DECISION not in (d['S'], d['Sp']): F.append('No se cumple ninguno de los dos contrastes principales.')
    sec = [d['RG-Sp'], d['RG-S']]
    F.append('La atención aporta en RG: se cumplen los dos secundarios.' if sec == [CUMPLE]*2 else 'No se puede afirmar que la atención aporte en RG: '
             + ('algún secundario queda sin decisión.' if SIN_DECISION in sec else 'no se cumplen los dos secundarios.'))
    return F
