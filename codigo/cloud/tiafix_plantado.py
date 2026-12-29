"""TIA-LIF-MS: CONTROL POSITIVO PLANTADO sobre BTC real (revisión r300; plan: plans/PREREG_TIALIFMS_PLANTADO.md). Pedido del usuario 2026-10-19 ≈ 02:28 UTC:
«mejorar nuestra red TIA-LIF-MS con criterio cientifico». Pregunta: si M1/M2 (atencion en BTC real) salen nulos, ¿es porque BTC no tiene un patron que
la atencion pueda leer, o porque TIA-LIF-MS no tendria POTENCIA para encontrarlo con este tamano de muestra y este ruido?
- Datos: panel D (desarrollo), bloque 3 (entrena con los bloques 0-2, evalua en el 3, dias distintos), los MISMOS rasgos reales F1 y el MISMO protocolo
  de tiafix_real.entrenar (no se modifica: aqui solo se sustituye HT.datos en este proceso). Solo cambia la ETIQUETA, en entrenamiento Y en prueba:
    Z_t = 1{G[m*, 0] > 0}, con m* = el minuto, entre los retardos 10..31 de la ventana, de MAYOR |G[:, 9]|; G = rasgos ESTANDARIZADOS con los bloques < 3
    (los que ve la red): col 0 = log-rend. de 1 min (> media de entrenamiento), col 9 = ofi de 1 min / profundidad (mayor |z-score|) (revisión r301)
    (busqueda por CONTENIDO, causal, FUERA de la media de las 10 ultimas posiciones que ya lee MS_SIN; revisión r300)
    Y'_t = Z_t con probabilidad q (sorteo por fila con semilla fija 20261901) y la Y real si no. q = 1 es el control de CAPACIDAD.
- Una sola fuente de etiquetas: `preparar q` las escribe (y los oraculos) y los procesos de entrenamiento las leen con asercion de filas.
- Oraculos exactos con la mezcla real (revisión r300): AUC(Y', Z) y LOGIT_C con los rasgos F1 del ultimo minuto, sin y con Z como rasgo extra.
Uso: python tiafix_plantado.py preparar <q>
     python tiafix_plantado.py entrenar <q> <semilla> <MS|MS_SIN>
     python tiafix_plantado.py evaluar <q>
     python tiafix_plantado.py calibrar          (adenda r303: q* con la particion interna de los bloques 0-2)"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, '..'))
import tialif_2h as T2                                                                            # importa recursos antes que numpy
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import h1min_tia as HT
import tiafix_real as TR
import numpy as np

CONJ, CUAL, BB, SEM_MEZCLA = 'D', 'F1', 3, 20261901
LAG_MIN, LAG_MAX, CLAVE, VALOR = 10, 31, 9, 0
SEMILLAS = (20261101, 20262101, 20263101)
DIRP = RAIZ + '/logs_cloud/tiafix/plantado'
_DATOS = HT.datos


def nom_q(q): return f'q{float(q):g}'.replace('.', 'p')
def fichero_etiquetas(q): return os.path.join(DIRP, f'etiquetas_{nom_q(q)}.npz')
def fichero_red(q, semilla, variante): return os.path.join(DIRP, f'pl_{nom_q(q)}_{variante}_{semilla}.npz')


def etiqueta_z(G, pos):
    """Z por fila: en las posiciones p-31..p-10 de su ventana, el minuto de mayor |G[:, CLAVE]|; Z = 1{G[ese minuto, VALOR] > 0}."""
    off = np.arange(-LAG_MAX, -LAG_MIN + 1); j = np.abs(G[pos[:, None] + off[None], CLAVE]).argmax(1)
    return (G[pos - LAG_MAX + j, VALOR] > 0).astype(np.int64)


def preparar(q):
    from nucleo_teorias.adaptadores.lectura_c import LecturaReglaC                                   # LOGIT_C de H-1MIN (h1min_modelos.m_logit_c)
    from h1min_ga import auc
    T2.TP.recursos.limitar(); os.makedirs(DIRP, exist_ok=True)
    G, Y, M, pos, bloque, y = _DATOS(CONJ, CUAL, BB)
    z = etiqueta_z(G, pos); sust = np.random.default_rng(SEM_MEZCLA).random(len(pos)) < q; yp = np.where(sust, z, y).astype(np.int8)
    tmp = fichero_etiquetas(q)[:-4] + '_tmp.npz'; np.savez(tmp, yp=yp, z=z.astype(np.int8), sust=sust, pos=pos); os.replace(tmp, fichero_etiquetas(q))   # atomico (r301)
    P = dict(np.load(f'{RAIZ}/logs_cloud/h1min/panel_{CONJ}.npz'))
    assert np.array_equal(P['dia'].astype(np.int64) * 1440 + P['minuto'].astype(np.int64), pos) and np.array_equal(P['bloque'], bloque)
    m = np.array(json.load(open(RAIZ + '/logs_cloud/h1min/GA_real.json'))['mascara'], bool)                # rasgos F1 = h1min_modelos.rasgos(P, 'F1')
    X = np.hstack([P['X'].astype(np.float64), P['I'][:, m].astype(np.float64)]); tr, ev = np.flatnonzero(bloque < BB), np.flatnonzero(bloque == BB)
    est = lambda A: np.nan_to_num((A - A[tr].mean(0)) / (A[tr].std(0) + 1e-12), nan=0.0)
    lc = lambda A: LecturaReglaC().fit(A[tr], yp[tr]).predict_proba(A[ev])[:, 1]
    p0 = lc(est(X)); p1 = lc(est(np.hstack([X, z[:, None].astype(np.float64)])))
    r = {'q': q, 'n_ev': int(len(ev)), 'frac_sustituida_ev': float(sust[ev].mean()), 'media_z_ev': float(z[ev].mean()), 'media_yp_ev': float(yp[ev].mean()),
         'AUC_Yreal_Z_ev': auc(y[ev], z[ev]), 'AUC_oraculo_Z': auc(yp[ev], z[ev]), 'AUC_LOGIT_C': auc(yp[ev], p0), 'AUC_LOGIT_C_mas_Z': auc(yp[ev], p1)}
    r['ganancia_LOGIT_al_anadir_Z'] = r['AUC_LOGIT_C_mas_Z'] - r['AUC_LOGIT_C']
    tmp = os.path.join(DIRP, f'logit_{nom_q(q)}_tmp.npz'); np.savez(tmp, ev=ev, p_logit=p0, p_logit_z=p1); os.replace(tmp, os.path.join(DIRP, f'logit_{nom_q(q)}.npz'))
    fo = os.path.join(DIRP, f'oraculo_{nom_q(q)}.json'); json.dump(r, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)          # el json es la marca de "listo"
    print('ORACULO', json.dumps(r), flush=True)


REJILLA_QSTAR, OBJ_GANANCIA = (0.10, 0.15, 0.20, 0.25, 0.30), 0.025


def calibrar():
    """Adenda r303 (revisión): q* = el MENOR q de la rejilla cuya ganancia del LOGIT_C al anadir Z llega a 0,025 en una particion INTERNA por dias de los
    bloques 0-2 (LOGIT_C ajustado y estandarizado en el 80 % primero de los dias, AUC en el 20 % ultimo); el bloque 3 NO interviene. Si ninguno llega,
    no hay q* y la rejilla no se amplia. Mismo sorteo anidado que preparar (semilla 20261901). Escribe calibracion_qstar.json y cola_q.txt."""
    from nucleo_teorias.adaptadores.lectura_c import LecturaReglaC
    from h1min_ga import auc
    T2.TP.recursos.limitar(); os.makedirs(DIRP, exist_ok=True)
    G, Y, M, pos, bloque, y = _DATOS(CONJ, CUAL, BB); z = etiqueta_z(G, pos); u = np.random.default_rng(SEM_MEZCLA).random(len(pos))
    P = dict(np.load(f'{RAIZ}/logs_cloud/h1min/panel_{CONJ}.npz'))
    assert np.array_equal(P['dia'].astype(np.int64) * 1440 + P['minuto'].astype(np.int64), pos) and np.array_equal(P['bloque'], bloque)
    m = np.array(json.load(open(RAIZ + '/logs_cloud/h1min/GA_real.json'))['mascara'], bool)
    X = np.hstack([P['X'].astype(np.float64), P['I'][:, m].astype(np.float64)]); tr = np.flatnonzero(bloque < BB)
    dtr = pos[tr] // 1440; ud = np.unique(dtr); n8 = int(len(ud) * 0.8); fi, va = tr[np.isin(dtr, ud[:n8])], tr[np.isin(dtr, ud[n8:])]
    assert not np.intersect1d(pos[fi] // 1440, pos[va] // 1440).size and (bloque[va] < BB).all()
    est = lambda A: np.nan_to_num((A - A[fi].mean(0)) / (A[fi].std(0) + 1e-12), nan=0.0)
    X0, X1 = est(X), est(np.hstack([X, z[:, None].astype(np.float64)]))
    r = {'regla': 'q* = menor q de la rejilla con ganancia >= 0,025 en la particion interna (bloques 0-2); si ninguno, sin q* (revisión r303)',
         'rejilla': list(REJILLA_QSTAR), 'objetivo': OBJ_GANANCIA, 'n_ajuste': int(len(fi)), 'n_validacion_interna': int(len(va)),
         'dias_ajuste': int(n8), 'dias_validacion_interna': int(len(ud) - n8), 'por_q': {}}
    for q in (0.05,) + REJILLA_QSTAR + (1.0,):                                                         # 0,05 y 1: descriptivos, fuera de la regla
        yp = np.where(u < q, z, y); lc = lambda A: LecturaReglaC().fit(A[fi], yp[fi]).predict_proba(A[va])[:, 1]
        a0, a1 = auc(yp[va], lc(X0)), auc(yp[va], lc(X1))
        r['por_q'][f'{q:g}'] = {'AUC_LOGIT_C': a0, 'AUC_LOGIT_C_mas_Z': a1, 'ganancia': a1 - a0}; print('CALIBRAR', q, r['por_q'][f'{q:g}'], flush=True)
    ok = [q for q in REJILLA_QSTAR if r['por_q'][f'{q:g}']['ganancia'] >= OBJ_GANANCIA]; r['q_estrella'] = min(ok) if ok else None
    fo = os.path.join(DIRP, 'calibracion_qstar.json'); json.dump(r, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)
    fc = os.path.join(DIRP, 'cola_q.txt'); open(fc + '.tmp', 'w').write(f"{r['q_estrella']:g}:{nom_q(r['q_estrella'])}" if ok else ''); os.replace(fc + '.tmp', fc)
    print('Q_ESTRELLA', r['q_estrella'], flush=True)


def datos_plantados(q):
    def d(conjunto, cual, bb):
        assert (conjunto, cual, bb) == (CONJ, CUAL, BB), (conjunto, cual, bb)
        G, Y, M, pos, bloque, y = _DATOS(conjunto, cual, bb); E = np.load(fichero_etiquetas(q))
        assert np.array_equal(E['pos'], pos), 'las etiquetas plantadas no corresponden a estas filas'
        Y = Y.copy(); Y[pos] = E['yp'].astype(np.float32); return G, Y, M, pos, bloque, E['yp'].astype(int)
    return d


def entrenar(q, semilla, variante):
    """Escritura atomica (revisión r301): entrena sobre <nombre>_tmp y, si termina, renombra primero los pesos y al final el npz (la marca de completo)."""
    fin = fichero_red(q, semilla, variante); tmp = fin[:-4] + '_tmp.npz'
    HT.datos = datos_plantados(q); TR.entrenar(CONJ, BB, semilla, variante, tmp)
    os.replace(tmp[:-4] + '_pesos.pt', fin[:-4] + '_pesos.pt'); os.replace(tmp, fin)


def evaluar(q):
    """Lecturas fijadas en el plan §4: D = media de las semillas de AUC(MS) - AUC(MS_SIN) en D b3 con Y'; bootstrap de dias (el de tiafix_real_evaluar
    con un solo bloque); fraccion recuperada = D / ganancia del LOGIT_C al anadir Z (referente, no oraculo teorico; revisión r301)."""
    import tiafix_real_evaluar as TE
    from h1min_ga import auc
    TE.BL = (BB,)
    P = np.load(os.path.join(RAIZ + '/logs_cloud/h1min', f'panel_{CONJ}.npz')); b, dia = P['bloque'], P['dia']; n = len(b)
    yp = np.load(fichero_etiquetas(q))['yp'].astype(int); orc = json.load(open(os.path.join(DIRP, f'oraculo_{nom_q(q)}.json')))
    def pr(s, v, clave='pe'):
        f = fichero_red(q, s, v); assert os.path.exists(f), f'falta {f}'; z = np.load(f); ev = z['ev_filas']
        assert np.array_equal(np.sort(ev), np.flatnonzero(b == BB)) and np.isfinite(z[clave]).all(), f
        p = np.full(n, np.nan); p[ev] = z[clave]; return p
    MS = [pr(s, 'MS') for s in SEMILLAS]; SIN = [pr(s, 'MS_SIN') for s in SEMILLAS]
    c = TE.contraste(yp, b, dia, MS, SIN); ev = np.flatnonzero(b == BB)
    a_ms = [auc(yp[ev], p[ev]) for p in MS]; a_sin = [auc(yp[ev], p[ev]) for p in SIN]
    frac = c['D'] / orc['ganancia_LOGIT_al_anadir_Z'] if orc['ganancia_LOGIT_al_anadir_Z'] > 0 else None
    r = {'q': q, 'ETIQUETA': 'CONTROL POSITIVO con etiqueta ARTIFICIAL: mide capacidad, no senal natural de BTC (revisión r300)', 'oraculo': orc,
         'auc_por_semilla': {'MS': a_ms, 'MS_SIN': a_sin}, 'contraste_MS_menos_MS_SIN': c, 'fraccion_recuperada': frac,
         'MS_DETECTA': bool(c['p_centrado'] < 0.05 and c['D'] > 0 and c['positivas'] >= 2 and frac is not None and frac >= 0.5),
         'intervencion_ultima_fila_auc': {k: [auc(yp[ev], pr(s, 'MS', f'pe_{k}')[ev]) for s in SEMILLAS] for k in ('uniforme', 'permutada')},
         'perfil_retardo_medio_por_cabeza': np.mean([json.loads(str(np.load(fichero_red(q, s, 'MS'))['perfil_retardo'])) for s in SEMILLAS], 0).round(4).tolist()}
    r['masa_retardos_10_31_por_cabeza'] = [float(np.sum(h[LAG_MIN:LAG_MAX + 1])) for h in r['perfil_retardo_medio_por_cabeza']]
    r['descriptivo_AUC_medio'] = {'MS': float(np.mean(a_ms)), 'MS_SIN': float(np.mean(a_sin)), 'LOGIT_C': orc['AUC_LOGIT_C'], 'LOGIT_C_mas_Z': orc['AUC_LOGIT_C_mas_Z']}
    json.dump(r, open(os.path.join(DIRP, f'PLANTADO_{nom_q(q)}.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else int(o))
    print(json.dumps({k: v for k, v in r.items() if k != 'perfil_retardo_medio_por_cabeza'}, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else int(o)))


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'preparar': preparar(float(sys.argv[2]))
    elif a == 'entrenar': entrenar(float(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif a == 'evaluar': evaluar(float(sys.argv[2]))
    elif a == 'calibrar': calibrar()
    else: raise ValueError(a)
