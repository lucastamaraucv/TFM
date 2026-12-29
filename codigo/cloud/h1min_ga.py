"""H-1MIN, A: algoritmo genetico sobre los 62 indicadores AÑADIDOS a F0 (los 15 rasgos de H-L2H), SOLO en D (plans/PREREG_CLOUD_H1MIN_INDICADORES_MODELOS_TIA.md §3).
Aptitud = AUC agregada de las filas de prueba de los bloques de aptitud con el protocolo hacia delante de H-L2H (logistica C = 1 sobre rasgos
estandarizados con el entrenamiento de cada bloque; NaN de calentamiento -> 0 tras estandarizar) - LAMBDA * k.
Uso: python h1min_ga.py tiempo            (coste de una evaluacion)
     python h1min_ga.py ga <modo> <salida.json>   modo: real | placebo | positivo"""
import json, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, AQUI)
import recursos                                                                           # antes que numpy
from rutas import RAIZ                                                                    # raíz del repo (antes 'E:/TS-LIF' fijo del servidor; PC nueva 2026-10-20)
import numpy as np
from scipy.stats import rankdata

DIR = RAIZ + '/logs_cloud/h1min'; LAMBDA = 0.0002; NB = 5


def auc(y, p):
    r = rankdata(p); n1 = y.sum(); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


class Aptitud:
    def __init__(self, P, bloques_prueba=(1, 2, 3, 4), modo='real', y=None, submuestra=1):
        self.X0 = P['X'].astype(np.float64); self.I = (P['Ip'] if modo == 'placebo' else P['I']).astype(np.float64)
        self.y = P['y'].astype(int) if y is None else y; self.b = P['bloque']; self.bp = bloques_prueba; self.sub = submuestra; self.cache = {}
        self.g = np.random.default_rng(20261018)
        self.tr_idx = {b: np.flatnonzero(self.b < b) for b in bloques_prueba}
        if submuestra > 1: self.tr_idx = {b: np.sort(self.g.choice(v, len(v) // submuestra, replace=False)) for b, v in self.tr_idx.items()}
        self.te_idx = {b: np.flatnonzero(self.b == b) for b in bloques_prueba}

    def auc_mascara(self, m, agregada=False):
        """revisión r289: aptitud = MEDIA de los AUC por bloque (pesos iguales); la AUC agregada solo para reproducir el registro."""
        from sklearn.linear_model import LogisticRegression
        cols = np.flatnonzero(m); P, Y = [], []
        for b in self.bp:
            tr, te = self.tr_idx[b], self.te_idx[b]
            X = np.hstack([self.X0, self.I[:, cols]]) if len(cols) else self.X0
            mu = np.nanmean(X[tr], 0); sd = np.nanstd(X[tr], 0) + 1e-12
            Z = lambda i: np.nan_to_num((X[i] - mu) / sd, nan=0.0)
            mod = LogisticRegression(C=1.0, max_iter=2000).fit(Z(tr), self.y[tr]); P.append(mod.predict_proba(Z(te))[:, 1]); Y.append(self.y[te])
        if agregada: return auc(np.concatenate(Y), np.concatenate(P))
        return float(np.mean([auc(y, p) for y, p in zip(Y, P)]))

    def __call__(self, m):
        k = m.tobytes()
        if k not in self.cache: a = self.auc_mascara(m); self.cache[k] = (a, a - LAMBDA * int(m.sum()))
        return self.cache[k]


PRESUPUESTO = {'real': (40, 30), 'placebo': (20, 15), 'nulo': (20, 15), 'positivo': (20, 15)}
SEMILLA = 20261018; P_INI = 0.1; P_CRUCE = 0.9; ELITE = 2; TORNEO = 3; PACIENCIA = 8; NI = 62


def etiquetas_modo(P, modo, cols):
    if modo == 'nulo':
        # revisión r288-r289: NULO completo con la dependencia temporal intacta = DESPLAZAMIENTO CIRCULAR de las etiquetas dentro de cada dia, con un
        # desfase uniforme en [120, n_dia - 120] filas (semilla 20261020), fijado antes de ejecutar
        g = np.random.default_rng(20261020); y = P['y'].astype(int).copy()
        for d in np.unique(P['dia']):
            i = np.flatnonzero(P['dia'] == d); s = int(g.integers(120, len(i) - 120)); y[i] = np.roll(y[i], s)
        return y
    if modo == 'positivo':                                                               # control POSITIVO: la direccion depende de rsi14
        g = np.random.default_rng(20261021); r = P['I'][:, cols.index('rsi14')].astype(np.float64); z = (r - np.nanmean(r)) / np.nanstd(r)
        return (0.3 * np.nan_to_num(z) + g.normal(0, 1, len(z)) > 0).astype(int)
    return None


def ga(modo, salida):
    P = dict(np.load(os.path.join(DIR, 'panel_D.npz'))); cols = json.load(open(os.path.join(DIR, 'panel_D.json')))['columnas_ind']
    A = Aptitud(P, bloques_prueba=(1, 2, 3), modo='placebo' if modo == 'placebo' else 'real', y=etiquetas_modo(P, modo, cols))
    npop, ngen = PRESUPUESTO[modo]; g = np.random.default_rng(SEMILLA)
    pop = [np.zeros(NI, bool)] + [g.random(NI) < P_INI for _ in range(npop - 1)]                   # F0 (sin indicadores) dentro de la poblacion inicial
    base_auc, _ = A(np.zeros(NI, bool)); hist = []; mejor_f, sin = -1.0, 0; t0 = time.time()
    for gen in range(ngen):
        apt = [A(m) for m in pop]; f = np.array([a[1] for a in apt]); o = np.argsort(-f)
        b = pop[o[0]]; hist.append({'gen': gen, 'aptitud': float(f[o[0]]), 'auc': float(apt[o[0]][0]), 'k': int(b.sum()), 'indicadores': [cols[i] for i in np.flatnonzero(b)],
                                    'evaluaciones': len(A.cache), 'seg': round(time.time() - t0)})
        print(json.dumps(hist[-1], ensure_ascii=False), flush=True); recursos.vigilar(f'gen {gen}')
        if f[o[0]] > mejor_f + 1e-12: mejor_f, sin = f[o[0]], 0
        else:
            sin += 1
            if sin >= PACIENCIA: break
        nueva = [pop[i].copy() for i in o[:ELITE]]
        while len(nueva) < npop:
            pa = [pop[min(g.integers(0, npop, TORNEO), key=lambda i: -f[i])] for _ in range(2)]
            h = np.where(g.random(NI) < 0.5, pa[0], pa[1]) if g.random() < P_CRUCE else pa[0].copy()
            h = h ^ (g.random(NI) < 1.0 / NI); nueva.append(h)
        pop = nueva
    todos = sorted(((v[1], v[0], np.frombuffer(k, dtype=bool)) for k, v in A.cache.items()), key=lambda x: -x[0])
    S = todos[0][2]; por_k = {}
    for fa, au, m in todos:
        k = int(m.sum())
        if k <= 10 and k not in por_k: por_k[k] = {'auc': au, 'indicadores': [cols[i] for i in np.flatnonzero(m)]}
    res = {'modo': modo, 'presupuesto': [npop, ngen], 'lambda': LAMBDA, 'bloques_aptitud': [1, 2, 3], 'auc_F0': base_auc, 'S_estrella': [cols[i] for i in np.flatnonzero(S)],
           'mascara': S.astype(int).tolist(), 'auc_S': todos[0][1], 'aptitud_S': todos[0][0], 'ganancia_auc': todos[0][1] - base_auc, 'mejor_por_k': por_k,
           'evaluaciones': len(A.cache), 'historial': hist}
    if modo == 'positivo': res['control_positivo_pasa'] = bool('rsi14' in res['S_estrella'] and res['ganancia_auc'] > 0.02)
    json.dump(res, open(salida, 'w'), indent=1, ensure_ascii=False); print('FIN_GA', modo, json.dumps({k: res[k] for k in ('auc_F0', 'auc_S', 'ganancia_auc', 'S_estrella')}, ensure_ascii=False), flush=True)


def retencion(f_ga, salida):
    """revisión r288: S* congelado, evaluado UNA vez en el bloque 4 de D (entrenado con los bloques 0-3), frente a F0."""
    P = dict(np.load(os.path.join(DIR, 'panel_D.npz'))); r = json.load(open(f_ga)); A = Aptitud(P, bloques_prueba=(4,))
    m = np.array(r['mascara'], bool); a0 = A.auc_mascara(np.zeros(NI, bool)); a1 = A.auc_mascara(m)
    out = {'S_estrella': r['S_estrella'], 'auc_F0_b4': a0, 'auc_F1_b4': a1, 'dif': a1 - a0}; json.dump(out, open(salida, 'w'), indent=1); print('RETENCION', out, flush=True)


def tiempo():
    P = dict(np.load(os.path.join(DIR, 'panel_D.npz'))); A = Aptitud(P); g = np.random.default_rng(1)
    for nom, m in (('F0', np.zeros(62, bool)), ('F0+6', g.random(62) < 0.1), ('F0+62', np.ones(62, bool))):
        t0 = time.process_time(); a = A.auc_mascara(m); print(nom, int(m.sum()), f'AUC {a:.5f}', f'{time.process_time() - t0:.1f} s', flush=True)


if __name__ == '__main__':
    recursos.limitar()
    if sys.argv[1] == 'tiempo': tiempo()
    elif sys.argv[1] == 'ga': ga(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'retencion': retencion(sys.argv[2], sys.argv[3])
