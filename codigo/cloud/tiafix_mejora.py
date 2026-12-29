"""MEJORA DE LA ATENCION DE TIA-LIF-MS con BTC + senal escondida (plans/PREREG_TIALIFMS_MEJORA_PLANTADO.md; revisión r313). Pedido del usuario
2026-10-19 ~13:50 UTC: «mejora el mecanismo de atencion de tia lif ms con revisión analiza y experimenta con datos parecidos a btc con senal escondida».
Banco = el control plantado (D b3, rasgos REALES F1, Y' = Z con q; tiafix_plantado). Variantes de UNA sola diferencia, cada una con su MS_SIN pareada
(mismo cambio, semilla y protocolo). No modifica tiafix_real.py, tiafix_plantado.py ni tiafix_atencion.py: parchea HT en ESTE proceso.
- ULT (H6): perdida solo en la ULTIMA posicion (mascara mb = 0 en las posiciones < T-1; LAST_W y l_att sin cambios).
- MAG (H3): columna extra |G[:, 9]| (magnitud de la clave del plantado), estandarizada con las filas de entrenamiento (bloques < 3). DIAGNOSTICO.
- Regla 2 (confirmacion; fijada antes de entrenar ninguna variante): Z2 = 1{G[m2, 0] > 0}, m2 = argmax |G[:, 13]| en los retardos 5..25.
Uso: python tiafix_mejora.py entrenar <ULT|MAG|EP> <regla 1|2> <q> <semilla> <MS|MS_SIN>
     python tiafix_mejora.py preparar2
     python tiafix_mejora.py cribado
     python tiafix_mejora.py humo"""
import json, os, sys
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, '..'))
import tialif_2h as T2                                                                            # importa recursos antes que numpy
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import h1min_tia as HT
import tiafix_real as TR
import tiafix_plantado as PL
import numpy as np

DIRM = RAIZ + '/logs_cloud/tiafix/mejora'; SEM_CRIBADO = 20261131; UMBRAL_FRAC = 0.40
R2_CLAVE, R2_LAG_MIN, R2_LAG_MAX = 13, 5, 25
_PERDIDA = HT.perdida_mascara


def fichero(variante, regla, q, semilla, brazo, d=DIRM): return os.path.join(d, f'mj_{variante}_r{regla}_{PL.nom_q(q)}_{brazo}_{semilla}.npz')
def fichero_r2(q): return os.path.join(PL.DIRP, f'etiquetas_r2_{PL.nom_q(q)}.npz')


def etiqueta_z2(G, pos):
    off = np.arange(-R2_LAG_MAX, -R2_LAG_MIN + 1); j = np.abs(G[pos[:, None] + off[None], R2_CLAVE]).argmax(1)
    return (G[pos - R2_LAG_MAX + j, PL.VALOR] > 0).astype(np.int64)


def datos_regla(regla, q):
    if regla == 1: return PL.datos_plantados(q)
    def d(conjunto, cual, bb):
        assert (conjunto, cual, bb) == (PL.CONJ, PL.CUAL, PL.BB), (conjunto, cual, bb)
        G, Y, M, pos, bloque, y = PL._DATOS(conjunto, cual, bb); E = np.load(fichero_r2(q))
        assert np.array_equal(E['pos'], pos), 'las etiquetas de la regla 2 no corresponden a estas filas'
        Y = Y.copy(); Y[pos] = E['yp'].astype(np.float32); return G, Y, M, pos, bloque, E['yp'].astype(int)
    return d


def con_magnitud(datos):
    def d(conjunto, cual, bb):
        G, Y, M, pos, bloque, y = datos(conjunto, cual, bb); a = np.abs(G[:, PL.CLAVE]).astype(np.float64); tr = pos[bloque < bb]
        mg = ((a - a[tr].mean()) / (a[tr].std() + 1e-12)).astype(G.dtype)
        return np.hstack([G, mg[:, None]]), Y, M, pos, bloque, y
    return d


def solo_ultima(red, xb, yb, mb, wn, wp, con_atencion=True):
    mb = mb.clone(); mb[:, :-1] = 0                                                               # H6: solo la ultima posicion de la ventana
    return _PERDIDA(red, xb, yb, mb, wn, wp, con_atencion)


def entrenar(variante, regla, q, semilla, brazo, d=DIRM):
    os.makedirs(d, exist_ok=True); fin = fichero(variante, regla, q, semilla, brazo, d); tmp = fin[:-4] + '_tmp.npz'
    if os.path.exists(fin): print('ya existe', fin, flush=True); return
    HT.datos = datos_regla(regla, q); HT.perdida_mascara = _PERDIDA
    if variante == 'MAG': HT.datos = con_magnitud(HT.datos)
    elif variante == 'ULT': HT.perdida_mascara = solo_ultima
    elif variante == 'EP': HT.MAX_EP_MIN = 16
    elif variante != 'BASE': raise ValueError(variante)
    print('MEJORA', variante, 'regla', regla, 'q', q, 'semilla', semilla, brazo, flush=True)
    TR.entrenar(PL.CONJ, PL.BB, semilla, brazo, tmp)
    os.replace(tmp[:-4] + '_pesos.pt', fin[:-4] + '_pesos.pt'); os.replace(tmp, fin); print('FIN_MEJORA', os.path.basename(fin), flush=True)


def preparar2(q=1.0):
    """Etiquetas y oraculo de la regla 2 (el mismo calculo que tiafix_plantado.preparar con Z2)."""
    from nucleo_teorias.adaptadores.lectura_c import LecturaReglaC
    from h1min_ga import auc
    T2.TP.recursos.limitar(); G, Y, M, pos, bloque, y = PL._DATOS(PL.CONJ, PL.CUAL, PL.BB)
    z = etiqueta_z2(G, pos); sust = np.random.default_rng(PL.SEM_MEZCLA).random(len(pos)) < q; yp = np.where(sust, z, y).astype(np.int8)
    off = np.arange(-R2_LAG_MAX, -R2_LAG_MIN + 1); k = np.sort(np.abs(G[pos[:, None] + off[None], R2_CLAVE]), 1)
    tmp = fichero_r2(q)[:-4] + '_tmp.npz'; np.savez(tmp, yp=yp, z=z.astype(np.int8), sust=sust, pos=pos); os.replace(tmp, fichero_r2(q))
    P = dict(np.load(f'{RAIZ}/logs_cloud/h1min/panel_{PL.CONJ}.npz'))
    assert np.array_equal(P['dia'].astype(np.int64) * 1440 + P['minuto'].astype(np.int64), pos) and np.array_equal(P['bloque'], bloque), 'panel y rejilla desalineados'   # r314
    m = np.array(json.load(open(RAIZ + '/logs_cloud/h1min/GA_real.json'))['mascara'], bool)
    X = np.hstack([P['X'].astype(np.float64), P['I'][:, m].astype(np.float64)]); tr, ev = np.flatnonzero(bloque < PL.BB), np.flatnonzero(bloque == PL.BB)
    est = lambda A: np.nan_to_num((A - A[tr].mean(0)) / (A[tr].std(0) + 1e-12), nan=0.0)
    lc = lambda A: LecturaReglaC().fit(A[tr], yp[tr]).predict_proba(A[ev])[:, 1]
    p0 = lc(est(X)); p1 = lc(est(np.hstack([X, z[:, None].astype(np.float64)])))
    r = {'regla': 2, 'q': q, 'n_ev': int(len(ev)), 'media_z_ev': float(z[ev].mean()), 'AUC_Yreal_Z_ev': auc(y[ev], z[ev]), 'AUC_oraculo_Z': auc(yp[ev], z[ev]),
         'AUC_LOGIT_C': auc(yp[ev], p0), 'AUC_LOGIT_C_mas_Z': auc(yp[ev], p1), 'frac_empate_top2_lt_1e-6': float((k[:, -1] - k[:, -2] < 1e-6).mean()),
         'corr_Z_Z1': float(np.corrcoef(z, PL.etiqueta_z(G, pos))[0, 1])}
    r['ganancia_LOGIT_al_anadir_Z'] = r['AUC_LOGIT_C_mas_Z'] - r['AUC_LOGIT_C']
    fo = os.path.join(PL.DIRP, f'oraculo_r2_{PL.nom_q(q)}.json'); json.dump(r, open(fo + '.tmp', 'w'), indent=1); os.replace(fo + '.tmp', fo)
    print('ORACULO_R2', json.dumps(r), flush=True)


def resumen_red(f, yp):
    from h1min_ga import auc
    z = np.load(f); r = {'auc': auc(yp[z['ev_filas']], z['pe']), 'hist': json.loads(str(z['hist']))}
    r['mejor_epoca'] = int(np.argmin([h['loss_val_ultima'] for h in r['hist']])); r['epocas'] = len(r['hist'])
    if 'perfil_retardo' in z.files:
        pr = np.array(json.loads(str(z['perfil_retardo']))); r['masa_10_31_por_cabeza'] = pr[:, PL.LAG_MIN:PL.LAG_MAX + 1].sum(1).round(4).tolist()
        r['auc_uniforme'], r['auc_permutada'] = auc(yp[z['ev_filas']], z['pe_uniforme']), auc(yp[z['ev_filas']], z['pe_permutada'])
    return r


def cribado():
    """Lectura del cribado (§3): fraccion_v frente a la base del plantado; PRIORIZA si fraccion_v >= 0,40 y AUC MS_v > AUC MS_SIN_v. revisión r314: exige los
    ficheros de ULT y MAG (si falta alguno: INCOMPLETO) y, si priorizan las dos, se elige la de mayor fraccion; si ninguna, NINGUNA."""
    yp = np.load(PL.fichero_etiquetas(1.0))['yp'].astype(int); gan = json.load(open(os.path.join(PL.DIRP, 'oraculo_q1.json')))['ganancia_LOGIT_al_anadir_Z']
    base = json.load(open(os.path.join(PL.DIRP, 'PLANTADO_q1.json')))
    out = {'ETIQUETA': 'CRIBADO EXPLORATORIO (1 semilla): solo prioriza; no es confirmacion (revisión r313)', 'ganancia_LOGIT_Z': gan,
           'base': {'auc_MS': base['auc_por_semilla']['MS'], 'auc_MS_SIN': base['auc_por_semilla']['MS_SIN'], 'fraccion': base['fraccion_recuperada']}, 'variantes': {}}
    for v in ('ULT', 'MAG', 'EP'):
        f = {b: fichero(v, 1, 1.0, SEM_CRIBADO, b) for b in ('MS', 'MS_SIN')}
        if not all(os.path.exists(x) for x in f.values()):
            if v != 'EP': out['variantes'][v] = 'INCOMPLETO: falta ' + ', '.join(os.path.basename(x) for x in f.values() if not os.path.exists(x))
            continue
        R = {b: resumen_red(x, yp) for b, x in f.items()}; frac = (R['MS']['auc'] - R['MS_SIN']['auc']) / gan
        out['variantes'][v] = {**R, 'fraccion': frac, 'PRIORIZA': bool(frac >= UMBRAL_FRAC and R['MS']['auc'] > R['MS_SIN']['auc'])}
        print('CRIBADO', v, 'MS', round(R['MS']['auc'], 4), 'MS_SIN', round(R['MS_SIN']['auc'], 4), 'fraccion', round(frac, 3), 'PRIORIZA', out['variantes'][v]['PRIORIZA'], flush=True)
    comp = {v: r for v, r in out['variantes'].items() if isinstance(r, dict)}
    if any(isinstance(r, str) for r in out['variantes'].values()): out['PRIORIZADA'] = 'INCOMPLETO'
    else:
        cand = {v: r['fraccion'] for v, r in comp.items() if r['PRIORIZA']}; out['PRIORIZADA'] = max(cand, key=cand.get) if cand else 'NINGUNA'
    print('PRIORIZADA', out['PRIORIZADA'], flush=True)
    json.dump(out, open(os.path.join(DIRM, 'MEJORA_CRIBADO.json'), 'w'), indent=1, ensure_ascii=False); print('FIN_CRIBADO', flush=True)


def humo():
    """1 epoca minima de cada variante y brazo (carpeta aparte) para probar el camino completo, mas una comprobacion de la mascara de ULT."""
    import torch
    mb = torch.ones(2, HT.T_MIN); llamada = {}
    def espia(red, xb, yb, m, wn, wp, ca=True): llamada['mb'] = m; return torch.tensor(0.0)
    glob = _PERDIDA; globals()['_PERDIDA'] = espia; solo_ultima(None, None, None, mb, 1, 1); globals()['_PERDIDA'] = glob
    assert llamada['mb'][:, :-1].sum() == 0 and (llamada['mb'][:, -1] == 1).all() and (mb == 1).all(), 'mascara de ULT'
    HT.VENTANAS, HT.MAX_EP_MIN, HT.N_VAL, HT.N_CL = 640, 1, 256, 512
    for v in ('ULT', 'MAG'):
        for b in ('MS', 'MS_SIN'): entrenar(v, 1, 1.0, 20261101, b, d=os.path.join(DIRM, 'humo')); HT.MAX_EP_MIN = 1
    print('HUMO_MEJORA_OK', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'entrenar': entrenar(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    elif a == 'preparar2': preparar2()
    elif a == 'cribado': cribado()
    elif a == 'humo': humo()
    else: raise ValueError(a)
