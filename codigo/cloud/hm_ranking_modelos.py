"""CLOUD H-M: ranking UNIFICADO de modelos de IA para la dirección a 2 h (pre-registro plans/PREREG_CLOUD_HM_RANKING_MODELOS.md). DESCRIPTIVO.
27 unidades (BTC 7 bloques de N102; banco T 4 monedas × 4 últimos bloques; ETH 4 últimos bloques), mismas filas de entrenamiento (1 … s − 2) para todos.
Cada modelo con su librería oficial. Hiperparámetros fijados ANTES (banco del proyecto o recomendación estándar de la librería). Resultados por unidad guardados y reanudables.
Uso: python hm_ranking_modelos.py <dir_salida>
"""
import json, os, sys, time, warnings
AQUI = os.path.dirname(os.path.abspath(__file__))
for _p in (AQUI, os.path.join(AQUI, '..', 'temp_scripts', 'funsearch'), os.path.join(AQUI, '..', 'temp_scripts'), os.path.join(AQUI, '..')):
    if _p not in sys.path: sys.path.insert(0, _p)
import recursos
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import hl_evaluar as HL
from hr_ablacion_rsp import T0, LB
R0 = os.path.join(AQUI, '..', '..'); SEQ = 30; SEMILLAS = (701, 703); SEM_SEQ = (701,)     # secuencia: 1 semilla (desviación declarada, revisión r72)
LOTE = 256      # desviación declarada frente a N94 (64): con 34 000 filas, 64 costaría ≈ 15 h de CPU; ver pre-registro


# ---------------- modelos tabulares (entrada Z77) ----------------
def _std(Z, tr):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Z[tr]); return sc.transform(Z)


def m_logit(Z, y, tr, ev, **k): return HL.logit(Z, y, tr, ev)
def m_gbm(Z, y, tr, ev, **k): return HL.gbm(Z, y, tr, ev)


def _corte(tr): c = int(len(tr) * 0.8); return tr[:c], tr[c:]


def m_xgb(Z, y, tr, ev, **k):
    from xgboost import XGBClassifier
    a, b = _corte(tr); P = dict(learning_rate=0.05, max_depth=4, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, tree_method='hist', n_jobs=1, random_state=0, verbosity=0)
    m = XGBClassifier(n_estimators=1000, early_stopping_rounds=30, eval_metric='logloss', **P).fit(Z[a], y[a], eval_set=[(Z[b], y[b])], verbose=False)
    return XGBClassifier(n_estimators=int(m.best_iteration) + 1, **P).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]      # reajuste con TODO tr (revisión r71)


def m_lgbm(Z, y, tr, ev, **k):
    import lightgbm as lgb
    a, b = _corte(tr); P = dict(learning_rate=0.05, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=1, random_state=0, verbose=-1)
    m = lgb.LGBMClassifier(n_estimators=1000, **P).fit(Z[a], y[a], eval_set=[(Z[b], y[b])], callbacks=[lgb.early_stopping(30, verbose=False)])
    return lgb.LGBMClassifier(n_estimators=max(int(m.best_iteration_), 1), **P).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]


def m_cat(Z, y, tr, ev, **k):
    from catboost import CatBoostClassifier
    a, b = _corte(tr); P = dict(learning_rate=0.05, depth=4, thread_count=1, random_seed=0, verbose=False, allow_writing_files=False)
    m = CatBoostClassifier(iterations=1000, od_type='Iter', od_wait=30, **P).fit(Z[a], y[a], eval_set=(Z[b], y[b]))
    return CatBoostClassifier(iterations=int(m.get_best_iteration()) + 1, **P).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]


def m_rf(Z, y, tr, ev, **k):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=40, max_features='sqrt', n_jobs=1, random_state=0).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]


def m_et(Z, y, tr, ev, **k):
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(n_estimators=500, min_samples_leaf=40, max_features='sqrt', n_jobs=1, random_state=0).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]


def m_mlp(Z, y, tr, ev, **k):
    """MLP (32,), α 1e-2, Adam: épocas elegidas con validación TEMPORAL (20 % final, paciencia 10, escalador ajustado solo con el 80 %) y reajuste con TODO tr."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import log_loss
    a, b = _corte(tr); out = []
    for sem in SEMILLAS:
        sc = StandardScaler().fit(Z[a]); Xa, Xb = sc.transform(Z[a]), sc.transform(Z[b])
        c = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-2, max_iter=1, warm_start=True, random_state=sem); best, ep_b, pac = 1e9, 1, 0
        for ep in range(1, 301):
            c.fit(Xa, y[a]); vl = log_loss(y[b], c.predict_proba(Xb)[:, 1], labels=[0, 1])
            if vl < best - 1e-4: best, ep_b, pac = vl, ep, 0
            else:
                pac += 1
                if pac >= 10: break
        sc = StandardScaler().fit(Z[tr]); X = sc.transform(Z)
        c = MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-2, max_iter=1, warm_start=True, random_state=sem)
        for _ in range(ep_b): c.fit(X[tr], y[tr])
        out.append(c.predict_proba(X[ev])[:, 1])
    return np.mean(out, axis=0)


def m_knn(Z, y, tr, ev, **k):
    from sklearn.neighbors import KNeighborsClassifier
    X = _std(Z, tr); return KNeighborsClassifier(n_neighbors=200, n_jobs=1).fit(X[tr], y[tr]).predict_proba(X[ev])[:, 1]


def m_nb(Z, y, tr, ev, **k):
    from sklearn.naive_bayes import GaussianNB
    X = _std(Z, tr); return GaussianNB().fit(X[tr], y[tr]).predict_proba(X[ev])[:, 1]


def m_esn(Z, y, tr, ev, Zs=None, **k):
    """Echo State Network (reservoirpy): reservorio de 300 unidades sobre la secuencia [r/sd, |r|/sd − 0,8] (causal, en línea) + lectura logística C = 1."""
    from reservoirpy.nodes import Reservoir
    res = Reservoir(units=300, sr=0.9, lr=0.3, input_scaling=1.0, seed=0)
    S = res.run(Zs.astype(np.float64)); return HL.logit(S, y, tr, ev)


def m_rev1(Z, y, tr, ev, r=None, **k):
    """Referencia sin entrenamiento: reversión de 1 barra (puntuación = −r_t)."""
    return -r[ev]


# ---------------- modelos de secuencia (PyTorch; metodología del banco del proyecto, N94) ----------------
def m_seq(kind, Z, y, tr, ev, Zs=None, hibrido=True, **k):
    """Banco N94: h 32, dropout 0,3, AdamW 1e-3 (wd 1e-2), lotes LOTE (256; N94 usaba 64), ≤ 60 épocas, paciencia 8 con el 20 % final.
    revisión r71: el escalado de Z77 para elegir épocas se ajusta SOLO con el 80 %; después se reajusta con TODO tr el número de épocas elegido (misma semilla)."""
    import torch, torch.nn as nn
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1); h = 32
    trs = tr[tr >= SEQ]; cut = int(len(trs) * 0.8); A, B = trs[:cut], trs[cut:]
    W = lambda ids: torch.tensor(np.stack([Zs[i - SEQ + 1:i + 1] for i in ids]).astype(np.float32))        # incluye la barra t (cerrada)
    zst = lambda sc, ids: torch.tensor(sc.transform(Z[ids]).astype(np.float32)) if hibrido else None

    def red(sem):
        torch.manual_seed(sem); np.random.seed(sem)

        class M(nn.Module):
            def __init__(self):
                super().__init__(); self.kind = kind
                if kind == 'lstm': self.enc = nn.LSTM(2, h, batch_first=True)
                elif kind == 'gru': self.enc = nn.GRU(2, h, batch_first=True)
                elif kind == 'tcn': self.enc = nn.Sequential(nn.Conv1d(2, h, 3, padding=2, dilation=1), nn.GELU(), nn.Conv1d(h, h, 3, padding=4, dilation=2), nn.GELU(),
                                                             nn.Conv1d(h, h, 3, padding=8, dilation=4), nn.GELU())
                else:
                    self.inp = nn.Linear(2, h); self.pos = nn.Parameter(torch.zeros(1, SEQ, h))
                    self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 64, dropout=0.1, batch_first=True), 1)
                self.drop = nn.Dropout(0.3); self.out = nn.Linear(h + (77 if hibrido else 0), 2)

            def forward(self, x, z):
                if self.kind in ('lstm', 'gru'): e = self.enc(x)[0][:, -1]
                elif self.kind == 'tcn': e = self.enc(x.transpose(1, 2))[:, :, :x.shape[1]][:, :, -1]
                else: e = self.enc(self.inp(x) + self.pos)[:, -1]
                if z is not None: e = torch.cat([e, z], 1)
                return self.out(self.drop(e))
        m = M(); return m, torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)

    def epoca(m, opt, x, z, yy, sem_ep):
        lossf = nn.CrossEntropyLoss(); m.train(); g = torch.Generator().manual_seed(sem_ep); perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), LOTE):
            bb = perm[i:i + LOTE]; opt.zero_grad(); lossf(m(x[bb], z[bb] if z is not None else None), yy[bb]).backward(); opt.step()

    out = []
    for sem in SEM_SEQ:
        scA = StandardScaler().fit(Z[A]) if hibrido else None
        xa, xb, za, zb = W(A), W(B), zst(scA, A), zst(scA, B); ya, yb = torch.tensor(y[A], dtype=torch.long), torch.tensor(y[B], dtype=torch.long)
        m, opt = red(sem); best, ep_b, pac = 1e9, 1, 0
        for ep in range(1, 61):
            epoca(m, opt, xa, za, ya, sem * 1000 + ep); m.eval()
            with torch.no_grad(): vl = nn.CrossEntropyLoss()(m(xb, zb), yb).item()
            if vl < best - 1e-4: best, ep_b, pac = vl, ep, 0
            else:
                pac += 1
                if pac >= 8: break
        scT = StandardScaler().fit(Z[tr]) if hibrido else None
        xt, zt, yt = W(trs), zst(scT, trs), torch.tensor(y[trs], dtype=torch.long); m, opt = red(sem)
        for ep in range(1, ep_b + 1): epoca(m, opt, xt, zt, yt, sem * 1000 + ep)
        m.eval()
        with torch.no_grad(): out.append(torch.softmax(m(W(ev), zst(scT, ev)), 1).numpy()[:, 1])
        recursos.vigilar('seq ' + kind)
    return np.mean(out, axis=0)


MODELOS = {'LOGIT': m_logit, 'GBM_HistGB': m_gbm, 'XGBoost': m_xgb, 'LightGBM': m_lgbm, 'CatBoost': m_cat, 'RandomForest': m_rf, 'ExtraTrees': m_et,
           'MLP': m_mlp, 'kNN': m_knn, 'NaiveBayes': m_nb, 'ESN': m_esn, 'REV1_reversion': m_rev1,
           'LSTM_retornos': lambda *a, **k: m_seq('lstm', *a, hibrido=False, **k), 'LSTM_hibrido': lambda *a, **k: m_seq('lstm', *a, **k),
           'GRU_hibrido': lambda *a, **k: m_seq('gru', *a, **k), 'TCN_hibrido': lambda *a, **k: m_seq('tcn', *a, **k)}
# Transformer: NO evaluado en H-M (≈ 17 h de CPU); queda fuera del ranking común (revisión r72)


# ---------------- ampliación pedida por el usuario (2026-10-11): familias clásicas y k-means ----------------
def _decision(m, X, ev):
    return m.decision_function(X[ev]) if hasattr(m, 'decision_function') and not hasattr(m, 'predict_proba') else m.predict_proba(X[ev])[:, 1]


def m_lda(Z, y, tr, ev, **k):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    X = _std(Z, tr); return LinearDiscriminantAnalysis().fit(X[tr], y[tr]).predict_proba(X[ev])[:, 1]


def m_qda(Z, y, tr, ev, **k):
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    X = _std(Z, tr); return QuadraticDiscriminantAnalysis(reg_param=0.1).fit(X[tr], y[tr]).predict_proba(X[ev])[:, 1]


def m_svm_lineal(Z, y, tr, ev, **k):
    from sklearn.svm import LinearSVC
    X = _std(Z, tr); return LinearSVC(C=0.01, dual='auto', max_iter=5000, random_state=0).fit(X[tr], y[tr]).decision_function(X[ev])


def m_svm_rbf(Z, y, tr, ev, **k):
    """SVM RBF por aproximación de Nyström (500 componentes; el SVC exacto es O(n²) con 30 000 filas)."""
    from sklearn.kernel_approximation import Nystroem
    from sklearn.svm import LinearSVC
    X = _std(Z, tr); ny = Nystroem(gamma=1.0 / Z.shape[1], n_components=500, random_state=0).fit(X[tr])
    F = ny.transform(X); return LinearSVC(C=0.01, dual='auto', max_iter=5000, random_state=0).fit(F[tr], y[tr]).decision_function(F[ev])


def m_ridge(Z, y, tr, ev, **k):
    from sklearn.linear_model import RidgeClassifier
    X = _std(Z, tr); return RidgeClassifier(alpha=1.0).fit(X[tr], y[tr]).decision_function(X[ev])


def m_arbol(Z, y, tr, ev, **k):
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=6, min_samples_leaf=200, random_state=0).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]


def m_adaboost(Z, y, tr, ev, **k):
    from sklearn.ensemble import AdaBoostClassifier
    return AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=0).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]


def m_bagging(Z, y, tr, ev, **k):
    from sklearn.ensemble import BaggingClassifier
    from sklearn.tree import DecisionTreeClassifier
    return BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=40), n_estimators=50, max_samples=0.5, n_jobs=1, random_state=0).fit(Z[tr], y[tr]).predict_proba(Z[ev])[:, 1]


def m_kmeans(Z, y, tr, ev, **k):
    """k-means (no supervisado) usado como clasificador: 50 grupos sobre Z77 estandarizado (ajustados solo con tr);
    la puntuación es la frecuencia de subidas del grupo en tr con suavizado de Laplace."""
    from sklearn.cluster import KMeans
    X = _std(Z, tr); km = KMeans(n_clusters=50, n_init=10, random_state=0).fit(X[tr]); gtr = km.labels_
    sub = np.bincount(gtr, weights=y[tr], minlength=50); tot = np.bincount(gtr, minlength=50); frec = (sub + 1) / (tot + 2)
    return frec[km.predict(X[ev])]


def m_stacking(Z, y, tr, ev, **k):
    """Apilado CAUSAL (revisión r77): LOGIT + HistGB + LightGBM (scikit-learn / lightgbm) con meta-LOGIT. tr se parte en 5 bloques contiguos; las
    predicciones fuera de pliegue del bloque j salen de modelos base entrenados SOLO con los bloques anteriores (ventana expansiva, 1 barra de hueco
    por la etiqueta r[i+1]). El bloque 0 no tiene predicción causal y no entra en el meta-modelo. Después los base se reentrenan con todo tr."""
    import lightgbm as lgb
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    base = lambda: [make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
                    HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0),
                    lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, n_jobs=1, random_state=0, verbose=-1)]
    pz = lambda ms, X: np.column_stack([m.predict_proba(X)[:, 1] for m in ms])
    tr = np.asarray(tr); cortes = np.array_split(tr, 5); F, yy = [], []
    for c in cortes[1:]:
        a = tr[tr < c[0] - 1]; ms = [m.fit(Z[a], y[a]) for m in base()]; F.append(pz(ms, Z[c])); yy.append(y[c])
    meta = LogisticRegression(C=1.0, max_iter=3000).fit(np.vstack(F), np.concatenate(yy))
    return meta.predict_proba(pz([m.fit(Z[tr], y[tr]) for m in base()], Z[ev]))[:, 1]


EXTRA = {'LDA': m_lda, 'QDA': m_qda, 'SVM_lineal': m_svm_lineal, 'SVM_RBF_Nystroem': m_svm_rbf, 'RidgeClassifier': m_ridge, 'ArbolDecision': m_arbol,
         'AdaBoost': m_adaboost, 'Bagging': m_bagging, 'KMeans_clasificador': m_kmeans, 'Stacking_LOGIT_HGB_LGBM': m_stacking}
MODELOS.update(EXTRA)


def z77(r, I62, n_esc):
    from e20e22_canales import canales
    from indicadores62 import U_p, escalar
    n = len(r); i = np.arange(n); T = np.arange(1, n - 1); Z = np.zeros((n, 77))
    Z[T] = np.hstack([U_p(r, T, n_esc), canales(r, [5, 22, 60])[T], escalar(I62, i < n_esc)[T]]); return Z


def series():
    """(nombre, r, I62, bloques, n_esc, AUC de E20-A0C por bloque ya registrados)."""
    d = pd.read_csv(os.path.join(R0, 'datos_cloud', 'btc', 'btc_2h_dev.csv')); r = np.nan_to_num(d.r.values.astype(np.float64))
    I62 = pd.read_csv(os.path.join(R0, 'datos_cloud', 'btc', 'btc_2h_ind62_crudos.csv')).values.astype(np.float64)
    hr = json.load(open(os.path.join(R0, 'logs_cloud', 'hr', 'HR_btc_dev.json')))['brazos']['A0_PAR']['AUC_por_bloque']
    hrl = json.load(open(os.path.join(R0, 'logs_cloud', 'hr', 'HR_btc_dev.json')))['brazos']['LOGIT']['AUC_por_bloque']
    yield 'BTC', r, I62, [T0 + LB * j for j in range(7)], T0, hr, hrl
    hl2 = json.load(open(os.path.join(R0, 'logs_cloud', 'hl', 'HL2_bancoT.json')))
    for m in ('ATOM', 'VET', 'ALGO', 'ZEC'):
        dd = os.path.join(R0, 'datos_cloud', 'bancos', 'T_' + m); rr = np.nan_to_num(pd.read_csv(os.path.join(dd, 'serie.csv')).r.values.astype(np.float64)); n = len(rr)
        bl = [n - 1 - (4 - j) * LB for j in range(4)]
        assert bl == hl2['monedas'][m]['bloques_s'], f'bloques de {m} distintos de H-L2'
        yield m, rr, pd.read_csv(os.path.join(dd, 'ind62.csv')).values.astype(np.float64), bl, bl[0], hl2['monedas'][m]['metricas']['E0']['AUC_por_bloque'], hl2['monedas'][m]['metricas']['L0']['AUC_por_bloque']
    hl3 = json.load(open(os.path.join(R0, 'logs_cloud', 'hl', 'HL3_eth.json')))
    dd = os.path.join(R0, 'datos_cloud', 'bancos', 'X_ETH'); rr = np.nan_to_num(pd.read_csv(os.path.join(dd, 'serie.csv')).r.values.astype(np.float64)); n = len(rr)
    bl = [n - 1 - (4 - j) * LB for j in range(4)]
    assert bl == hl3['bloques_s'], 'bloques de ETH distintos de H-L3'
    yield 'ETH', rr, pd.read_csv(os.path.join(dd, 'ind62.csv')).values.astype(np.float64), bl, bl[0], hl3['metricas']['E0']['AUC_por_bloque'], hl3['metricas']['L0']['AUC_por_bloque']


SECUENCIA = ('LSTM_retornos', 'LSTM_hibrido', 'GRU_hibrido', 'TCN_hibrido')
PASADA = 1


def main(salida):
    global PASADA
    for PASADA in (1, 2):
        _main(salida)
        if PASADA == 1: resumen(json.load(open(os.path.join(salida, 'unidades.json'))), salida, provisional=True)   # parcial PROVISIONAL al terminar TODA la pasada 1
    resumen(json.load(open(os.path.join(salida, 'unidades.json'))), salida)


def _main(salida):
    from sklearn.metrics import roc_auc_score
    recursos.limitar(); t0 = time.time(); os.makedirs(salida, exist_ok=True); fu = os.path.join(salida, 'unidades.json')
    U = json.load(open(fu)) if os.path.exists(fu) else {}
    for nombre, r, I62, bloques, n_esc, e20, logit_ref in series():
        n = len(r); yd = np.zeros(n, int); yd[:-1] = (r[1:] > 0); Z = z77(r, I62, n_esc)
        sd = float(np.std(r[1:n_esc])); Zs = np.stack([r / sd, np.abs(r) / sd - 0.8], 1)
        for kb, s in enumerate(bloques):
            uid = f'{nombre}#b{kb}'; tr = np.arange(1, s - 1); ev = np.arange(s, s + LB); U.setdefault(uid, {'E20_A0C': float(e20[kb])})
            for mn, f in MODELOS.items():
                if mn in U[uid] or (PASADA == 1) == (mn in SECUENCIA): continue             # reanudable; pasada 1 = rápidos, pasada 2 = secuencia
                t1 = time.time(); p = f(Z, yd, tr, ev, Zs=Zs, r=r); U[uid][mn] = float(roc_auc_score(yd[ev], p))
                if mn == 'LOGIT':                                                            # regresión: mismos bloques y etiquetas que las fuentes de E20
                    dif = U[uid][mn] - float(logit_ref[kb]); U[uid]['_regresion_LOGIT'] = dif
                    assert abs(dif) < 1e-9, uid + ': LOGIT no reproduce la fuente (%.2e)' % dif
                json.dump(U, open(fu, 'w'), indent=1)
                print(uid, mn, '%.4f' % U[uid][mn], '%.0fs' % (time.time() - t1), 'total %.0fs RAM %.0f MB' % (time.time() - t0, recursos.ram_mb()), flush=True)



def resumen(U, salida, provisional=False):
    """Ranking DESCRIPTIVO: AUC medio y rango medio por unidad. Sin p de Friedman, CD de Nemenyi ni IC iid (unidades dependientes; revisión r71)."""
    from scipy.stats import rankdata
    df = pd.DataFrame(U).T; mods = [c for c in df.columns if not c.startswith('_')]; A = df[mods].values.astype(float)
    rk = np.vstack([rankdata(-a) for a in A]); rmed = rk.mean(0); e = df['E20_A0C'].values.astype(float)
    tab = sorted([(mods[j], float(A[:, j].mean()), float(rmed[j]), int((A[:, j] > e).sum())) for j in range(len(mods))], key=lambda x: x[2])
    pos = [t[0] for t in tab].index('E20_A0C') + 1
    res = {'ranking': [{'puesto': i + 1, 'modelo': t[0], 'AUC_medio': t[1], 'rango_medio': t[2], 'unidades_donde_supera_a_E20': t[3]} for i, t in enumerate(tab)],
           'posicion_E20_A0C': pos, 'n_modelos': len(mods), 'n_unidades': len(A), 'regresion_LOGIT_max': float(df['_regresion_LOGIT'].abs().max()),
           'alcance': 'colección especificada de modelos y configuraciones con entradas distintas (tabular Z77, secuencia de retornos, híbridos); no es una comparación pura de algoritmos',
           'advertencia': 'DESCRIPTIVO: 27 unidades ya usadas en desarrollo y dependientes entre sí; sin inferencia estadística'}
    if provisional: res['estado'] = 'PROVISIONAL: sin modelos de secuencia; el ranking final se publica al terminar la pasada 2'
    json.dump(res, open(os.path.join(salida, 'ranking_provisional.json' if provisional else 'ranking.json'), 'w'), indent=1)
    for t in res['ranking']: print('%2d %-20s AUC %.4f rango %.2f supera a E20 en %d/%d' % (t['puesto'], t['modelo'], t['AUC_medio'], t['rango_medio'], t['unidades_donde_supera_a_E20'], len(A)))
    print('E20-A0C en el puesto', pos, 'de', len(mods))


if __name__ == '__main__':
    main(*sys.argv[1:])
