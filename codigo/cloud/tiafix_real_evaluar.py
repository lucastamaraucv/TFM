"""TIA-LIF-MS con datos reales: contrastes del pre-registro (plans/PREREG_TIALIFMS_REAL_BTC_1MIN.md §3-§4).
D = media sobre las 3 semillas de [media por bloque (b3, b4) de AUC(A_s) - AUC(B_s)]; bootstrap pareado de DIAS dentro de cada bloque (los MISMOS dias
para todas las semillas y brazos; 2000 replicas, semilla 20261420); p unilateral centrado; regla M1/M2: p < 0,05, D > 0 y >= 2 de 3 semillas con Delta_s > 0.
Uso: python tiafix_real_evaluar.py <C|D>"""
import json, os, sys
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import numpy as np
from h1min_ga import auc

DH, DR = RAIZ + '/logs_cloud/h1min', RAIZ + '/logs_cloud/tiafix/real'
SEM, BL, NREP, SEM_B = (20261101, 20262101, 20263101), (3, 4), 2000, 20261420


def colocar(n, f, clave='pe'):
    z = np.load(f); q = np.full(n, np.nan); q[z['ev_filas']] = z[clave]; return q


def preds(conj, n, brazo, s, clave='pe', bloque=None):
    """revisión r298: aserciones de cobertura COMPLETA del bloque, indices unicos, sin NaN y las MISMAS filas de evaluacion en todos los ficheros."""
    q = np.full(n, np.nan)
    for bb in BL:
        f = os.path.join(DR, f'ms_{conj}_b{bb}_{brazo}_{s}.npz') if brazo in ('MS', 'MS_SIN') else os.path.join(DH, f'tia_{conj}_F1_b{bb}_{brazo}_{s}.npz')
        assert os.path.exists(f), f'falta {f}'
        z = np.load(f); ev = z['ev_filas']; v = z[clave]
        assert len(np.unique(ev)) == len(ev) == len(v) and np.isfinite(v).all(), f'indices o valores no validos en {f}:{clave}'
        if bloque is not None: assert np.array_equal(np.sort(ev), np.flatnonzero(bloque == bb)), f'cobertura incompleta en {f}'
        q[ev] = v
    return q


def media_bloques(y, p, b, idx=None):
    return float(np.mean([auc(y[i], p[i]) for i in ((np.flatnonzero(b == k) if idx is None else idx[k]) for k in BL)]))


def contraste(y, b, dia, PA, PB):
    """PA, PB: listas por semilla. Devuelve D, Delta_s, IC95 y p centrado."""
    ds = [media_bloques(y, a, b) - media_bloques(y, c, b) for a, c in zip(PA, PB)]; D = float(np.mean(ds))
    g = {k: [np.flatnonzero((b == k) & (dia == d)) for d in np.unique(dia[b == k])] for k in BL}; rng = np.random.default_rng(SEM_B); R = np.empty(NREP)
    for r in range(NREP):
        idx = {k: np.concatenate([g[k][i] for i in rng.integers(0, len(g[k]), len(g[k]))]) for k in BL}
        R[r] = np.mean([media_bloques(y, a, b, idx) - media_bloques(y, c, b, idx) for a, c in zip(PA, PB)])
    return {'D': D, 'Delta_por_semilla': ds, 'positivas': int(sum(d > 0 for d in ds)), 'ic95': [float(np.percentile(R, 2.5)), float(np.percentile(R, 97.5))],
            'p_centrado': float((1 + np.sum(R - D >= D)) / (1 + NREP))}


def evaluar(conj):
    P = np.load(os.path.join(DH, f'panel_{conj}.npz')); y = P['y'].astype(int); b = P['bloque']; dia = P['dia']; n = len(y)
    res = {'conjunto': conj, 'ETIQUETA': 'EXPLORATORIO NO PROSPECTIVO (revisión r298): C ya se abrio para H-1MIN y D es desarrollo; condicionado a las 3 semillas'}
    assert len(SEM) == 3
    MS = [preds(conj, n, 'MS', s, bloque=b) for s in SEM]; SIN = [preds(conj, n, 'MS_SIN', s, bloque=b) for s in SEM]
    c = contraste(y, b, dia, MS, SIN); c['PASA'] = bool(c['p_centrado'] < 0.05 and c['D'] > 0 and c['positivas'] >= 2); c['relevante_ge_0002'] = bool(c['D'] >= 0.002)
    res['M1' if conj == 'C' else 'M2'] = c
    res['auc_por_semilla'] = {'MS': [media_bloques(y, p, b) for p in MS], 'MS_SIN': [media_bloques(y, p, b) for p in SIN]}
    res['ensamble'] = {'MS': media_bloques(y, np.mean(MS, 0), b), 'MS_SIN': media_bloques(y, np.mean(SIN, 0), b)}
    iv = {k: [media_bloques(y, preds(conj, n, 'MS', s, f'pe_{k}', bloque=b), b) for s in SEM] for k in ('uniforme', 'permutada')}
    caida = {k: float(np.mean(res['auc_por_semilla']['MS']) - np.mean(v)) for k, v in iv.items()}
    res['intervencion'] = {'auc_por_semilla': iv, 'caida_media': caida, 'descriptivo_la_red_usa_la_atencion_caida_ge_0002': bool(all(v >= 0.002 for v in caida.values()))}
    perf = [np.array(json.loads(str(np.load(os.path.join(DR, f'ms_{conj}_b{bb}_MS_{s}.npz'))['perfil_retardo']))) for s in SEM for bb in BL]
    pm = np.mean(perf, 0); res['perfil_retardo_medio_por_cabeza'] = pm.round(4).tolist(); res['retardos_con_mas_peso'] = [list(np.argsort(-h)[:5]) for h in pm]
    if conj == 'C':
        ORI = [preds(conj, n, 'ATT', s, bloque=b) for s in SEM]; res['M3_MS_menos_TIA_original'] = contraste(y, b, dia, MS, ORI)
        e = np.full(n, np.nan)
        for bb in BL: z = np.load(os.path.join(DH, 'e20_C_F1', f'b{bb}.npz')); e[z['ev']] = z['p']
        ld = lambda f: np.load(os.path.join(DH, 'modelos_C_F1', f'{f}.npz'))['pred']
        res['descriptivo_b3_b4'] = {'TIA-LIF-MS (media por semilla)': float(np.mean(res['auc_por_semilla']['MS'])), 'TIA-LIF-MS (ensamble)': res['ensamble']['MS'],
                                    'TIA original (ensamble)': media_bloques(y, np.mean(ORI, 0), b), 'E20-A0C': media_bloques(y, e, b),
                                    'LOGIT_C': media_bloques(y, ld('LOGIT_C'), b), 'ExtraTrees': media_bloques(y, ld('ExtraTrees'), b)}
    f = os.path.join(DR, f'TIALIFMS_REAL_{conj}.json'); json.dump(res, open(f, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else int(o))
    print(json.dumps({k: v for k, v in res.items() if k != 'perfil_retardo_medio_por_cabeza'}, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else int(o)))


if __name__ == '__main__':
    evaluar(sys.argv[1])
