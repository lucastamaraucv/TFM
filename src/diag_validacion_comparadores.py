"""DIAGNOSTICO SOLO CON VALIDACION (8 192 filas fijas; no abre la prueba): compara las puntuaciones de A, Sp, S y los comparadores de la semilla 20261022.
Reproduce el AUC de validacion registrado, la correlacion de logits, el desacuerdo por fila y el promedio de pares. Uso: python diag_validacion_comparadores.py [hilos]"""
import sys, os, json, itertools
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch
import brazos as BZ, comparadores as CP, tia1s_modelo as TM
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias']))
X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(S['nombres']), S['t_dia'])
cand = S['ok'] & S['lab']; dd = S['dcod']; f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d))
rng0 = np.random.default_rng(int(P['semilla'])); mu, sd = TM.ajustar_escalado(X, f_tr, rng0); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fv = np.sort(rng0.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
assert np.array_equal(fv, np.load('C:/tscmp/out/prueba/A_s20261022/filas_validacion.npy')), 'filas de validacion distintas'
y = S['Y'][fv]; Yt = torch.from_numpy(S['Y']); sem = 20261022
def logits(red):
    red.eval(); out = []
    with torch.inference_mode():
        for a in range(0, len(fv), 1024): out.append(red(TM.ventanas(X, fv[a:a + 1024], T)))
    return torch.cat(out).numpy()
L, ref = {}, {}
for b in ('A', 'Sp', 'S'):
    r = BZ.hacer_red(b, T); r.load_state_dict(torch.load(f'C:/tscmp/out/prueba/{b}_s{sem}/pesos.pt', map_location='cpu')); L[b] = logits(r)
    ref[b] = json.load(open(f'C:/tscmp/out/prueba/{b}_s{sem}/FIN.json'))['auc_val_mejor']
for m in ('LSTM', 'GRU', 'DeepLOB', 'TCN', 'iTransformer', 'iTransformer_sinNorm'):
    d = f'C:/tscmp/out/comparadores/{m}_s{sem}'
    if not os.path.exists(d + '/FIN.json'): continue
    r = CP.hacer_comparador(m); r.load_state_dict(torch.load(d + '/pesos.pt', map_location='cpu')); L[m] = logits(r)
    ref[m] = json.load(open(d + '/FIN.json'))['auc_val_mejor']
sig = lambda z: 1 / (1 + np.exp(-z))
print('AUC validacion recalculada vs registrada (debe coincidir):')
for n, z in L.items(): print(f'  {n:22s} {TM.auc(y, sig(z)):.4f}  registrada {ref[n]:.4f}')
nom = list(L)
print('\nCorrelacion de Pearson entre logits (validacion):'); print('  ' + ' ' * 22 + ' '.join(f'{n[:7]:>7s}' for n in nom))
for a in nom: print(f'  {a:22s}' + ' '.join(f'{np.corrcoef(L[a], L[b])[0, 1]:7.3f}' for b in nom))
print('\nDesacuerdo de signo (logit>0) y quien acierta cuando discrepan (validacion):')
for a, b in (('A', 'LSTM'), ('A', 'GRU'), ('A', 'Sp'), ('LSTM', 'GRU')):
    if a in L and b in L:
        pa, pb = L[a] > 0, L[b] > 0; dis = pa != pb; ok_a = (pa == (y > 0.5))[dis].mean() if dis.any() else float('nan')
        print(f'  {a:5s} vs {b:5s}: discrepan {dis.mean()*100:5.1f} % de las filas; en ellas acierta {a} {ok_a*100:5.1f} % y {b} {(1-ok_a)*100:5.1f} %')
print('\nAUC del promedio de probabilidades de pares (validacion):')
for a, b in (('A', 'LSTM'), ('A', 'GRU'), ('A', 'DeepLOB'), ('LSTM', 'GRU'), ('A', 'Sp')):
    if a in L and b in L: print(f'  {a:5s}+{b:7s}: {TM.auc(y, (sig(L[a]) + sig(L[b])) / 2):.4f}   (individuales {TM.auc(y, sig(L[a])):.4f} y {TM.auc(y, sig(L[b])):.4f})')
for n in ('A', 'LSTM'):
    z = L[n]; print(f'\n{n}: logit medio {z.mean():+.3f}, desv {z.std():.3f}, p5/p50/p95 {np.percentile(z,5):+.2f}/{np.percentile(z,50):+.2f}/{np.percentile(z,95):+.2f}')
