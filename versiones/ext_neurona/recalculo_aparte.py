"""Recálculo independiente del resultado: AUC por rangos escrita aparte, remuestreo por bloques de 2 días escrito aparte y predicción de dos redes rehecha con el forward original y las neuronas LIF puestas a mano. No usa evaluar_tiempo ni evaluar_neurona."""
import sys, json, numpy as np, torch; from scipy.stats import rankdata; torch.set_num_threads(3)
Z = np.load('C:/tscmp/out/ext_neurona/pred_neurona.npz'); W = np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); F = np.load('C:/datos_tslif/micro_corte/c3/filas_fin.npz', allow_pickle=True); f = Z['f']; assert np.array_equal(f, W['f']); y = F['Y'][f].astype(int); dia = F['dd'][f]; J = json.load(open('C:/tscmp/out/ext_neurona/EVALUACION_NEURONA.json', encoding='utf-8'))
def auc(y, p): r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1*(n1 + 1)/2)/(n1*n0)
P = {(n, s): (Z if 'LIF' in n else W)[f'{n}_s{s}'].astype(np.float64) for n in ('RG', 'RG-S', 'RG-LIF', 'RG-S-LIF') for s in (201, 202, 203)}; A = {k: auc(y, p) for k, p in P.items()}; m = lambda n: np.mean([A[n, s] for s in (201, 202, 203)])
print('diferencia máxima de AUC con lo publicado', max(abs(A[n, s] - J['auc'][f'{n}_s{s}']) for n, s in A)); print({n: round(m(n), 5) for n in ('RG', 'RG-S', 'RG-LIF', 'RG-S-LIF')})
print('neurona', round(m('RG') - m('RG-LIF'), 6), 'interacción', round(m('RG') - m('RG-S') - m('RG-LIF') + m('RG-S-LIF'), 6))
u = np.unique(dia); ix = [np.flatnonzero(dia == d) for d in u]; rng = np.random.default_rng(987); B = 300; g = []
for b in range(B):
    st = rng.integers(0, 28, 14); i = np.concatenate([ix[(a + k) % 28] for a in st for k in (0, 1)]); c = {n: np.mean([auc(y[i], P[n, s][i]) for s in (201, 202, 203)]) for n in ('RG', 'RG-S', 'RG-LIF', 'RG-S-LIF')}; g.append((c['RG'] - c['RG-LIF'], c['RG'] - c['RG-S'] - c['RG-LIF'] + c['RG-S-LIF']))
print('intervalo del 97,5 % con', B, 'remuestreos propios', np.round(np.percentile(np.array(g), (1.25, 98.75), axis=0).T, 5).tolist())
