"""H-1MIN, C: E20-A0C a 1 min con libro (plans/PREREG_CLOUD_H1MIN_INDICADORES_MODELOS_TIA.md §5, §10.5).
- Reservorio CONGELADO de E20-A0C: logs_ind/e20_pd/n89/params_e20_s701.npz, in_seed 0, e20_rapido.simular_rapido (bit a bit = simular).
- Por dia (el estado se reinicia al empezar cada dia, en el minuto 0): r = retorno de 1 min del medio en la rejilla completa (minuto sin dato -> 0);
  escala = desviacion de r en las filas de entrenamiento; canales = [tanh(z/2) de F1 (z con la media y desviacion del entrenamiento; minutos sin
  rasgos -> 0), canales de amplitud (5, 22, 60) de e20e22_canales], como E20-A0C con sus 62 indicadores.
- Lectura: LecturaReglaC (regla de C del nucleo) sobre [estados (3001), F1 estandarizado]; por memoria (2 GB), como maximo 30 000 filas de
  entrenamiento por bloque, uniformes con semilla 20261018 (declarado: <= 60 000). La prueba usa TODAS las filas del bloque.
- Bloques 1..4 hacia delante (entrenar con los bloques < b). Guarda la probabilidad de cada fila de prueba.
Uso: python h1min_e20.py <D|C> <F0|F1> [bloques=1,2,3,4]"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI); sys.path.insert(0, os.path.join(AQUI, '..')); sys.path.insert(0, os.path.join(AQUI, '..', 'temp_scripts'))
import e20_rapido as ER                                                                   # importa recursos antes que numpy
import numpy as np
import hl2h_bookticker as H
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
from e20e22_canales import canales
from h1min_panel import dias
from h1min_ga import auc

DIR = RAIZ + '/logs_cloud/h1min'; PRM = RAIZ + '/logs_ind/e20_pd/n89/params_e20_s701.npz'; MAX_TR = 30000; SPANS = [5, 22, 60]


def rejilla_dia(Rj, Rsig, cols_ind, I, ti, t0):
    """Rasgos F0 + indicadores elegidos en la rejilla de 1440 minutos (minutos sin rasgos -> NaN) y r del medio."""
    Xr, _, _ = H.rasgos_dia(Rj, 1, filtrar=False); G = np.full((1440, Xr.shape[1] + len(cols_ind)), np.nan); G[60:1439, :Xr.shape[1]] = Xr
    if len(cols_ind):
        k = np.searchsorted(ti, t0 + np.arange(1440) * 60000); assert (ti[k] == t0 + np.arange(1440) * 60000).all(); G[:, Xr.shape[1]:] = I[k][:, cols_ind]
    lm = np.log(Rj['mid_cierre']); r = np.nan_to_num(np.r_[0.0, np.diff(lm)], nan=0.0)
    return G, r


def main(conjunto, cual, bloques=(1, 2, 3, 4)):
    ER.recursos.limitar()
    from nucleo_teorias.adaptadores.lectura_c import LecturaReglaC
    import pandas as pd
    P = dict(np.load(os.path.join(DIR, f'panel_{conjunto}.npz'))); R = dias(conjunto); nd = len(R)
    zi = np.load(os.path.join(DIR, 'ind62_1m.npz')); ti, I = zi['t'], zi['X']
    m = np.array(json.load(open(os.path.join(DIR, 'GA_real.json')))['mascara'], bool) if cual == 'F1' else np.zeros(62, bool); ci = np.flatnonzero(m)
    t0 = [int(pd.Timestamp(str(R[j]['dia']), tz='UTC').value // 10 ** 6) for j in range(nd)]
    REJ = [rejilla_dia(R[j], None, ci, I, ti, t0[j]) for j in range(nd)]; ER.recursos.vigilar('rejillas')
    prm = dict(np.load(PRM)); N = len(prm['alpha1']); y = P['y'].astype(int); b = P['bloque']; F1 = np.hstack([P['X'], P['I'][:, m]]).astype(np.float64)
    sal = os.path.join(DIR, f'e20_{conjunto}_{cual}'); os.makedirs(sal, exist_ok=True); g = np.random.default_rng(20261018); res = {}
    for bb in bloques:
        f = os.path.join(sal, f'b{bb}.npz')
        if os.path.exists(f): continue
        tr = np.flatnonzero(b < bb); ev = np.flatnonzero(b == bb); trs = np.sort(g.choice(tr, min(MAX_TR, len(tr)), replace=False))
        mu = np.nanmean(F1[tr], 0); sd = np.nanstd(F1[tr], 0) + 1e-12
        esc = float(np.std(np.concatenate([REJ[j][1] for j in np.unique(P['dia'][tr])])))
        t_ = time.process_time()

        def estados(filas):
            """[estados (3001), F1 estandarizado] de las filas dadas, en float64 (memoria: se llama por separado para entrenamiento y por dia en prueba)."""
            A = np.zeros((len(filas), 3 * N + 1 + F1.shape[1]), np.float64)
            for j in np.unique(P['dia'][filas]):
                idx = np.flatnonzero(P['dia'][filas] == j); G, r = REJ[j]
                ch = np.hstack([np.nan_to_num(np.tanh((G - mu) / sd / 2.0), nan=0.0), canales(r, SPANS)])
                X, _ = ER.simular_rapido(r, prm, esc, canales=ch, in_seed=0, registrar=P['minuto'][filas[idx]].astype(int)); A[idx, :3 * N + 1] = X
            A[:, 3 * N + 1:] = np.nan_to_num((F1[filas] - mu) / sd, nan=0.0)
            return A

        A = estados(trs); ER.recursos.vigilar(f'estados entrenamiento b{bb}')                     # pasada 1: entrenamiento, ajuste y liberar
        mod = LecturaReglaC().fit(A, y[trs]); del A
        print(f'{conjunto} {cual} b{bb} lectura ajustada C {mod.C_} cpu {time.process_time() - t_:.0f}s', flush=True)
        p = np.full(len(ev), np.nan)                                                              # pasada 2: prueba, dia a dia
        for j in np.unique(P['dia'][ev]):
            k = np.flatnonzero(P['dia'][ev] == j); p[k] = mod.predict_proba(estados(ev[k]))[:, 1]
        ER.recursos.vigilar(f'prueba b{bb}')
        np.savez(f, ev=ev, p=p, C=mod.C_); a = auc(y[ev], p); res[bb] = a
        print(f'{conjunto} {cual} E20 b{bb} AUC {a:.5f} C {mod.C_} cpu {time.process_time() - t_:.0f}s', flush=True); del mod; ER.recursos.vigilar(f'lectura b{bb}')
    print('FIN_E20', conjunto, cual, res, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], tuple(int(x) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 else (1, 2, 3, 4))
