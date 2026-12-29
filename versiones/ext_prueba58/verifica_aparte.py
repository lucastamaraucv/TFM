"""Comprobación independiente de RESULTADO.json con sklearn y otra forma de remuestrear (sin usar las rutinas del programa)."""
import numpy as np, json
from sklearn.metrics import roc_auc_score as auc
z=np.load('C:/tscmp/out/ext_prueba58/predicciones.npz'); q=np.load('C:/datos_tslif/micro_prueba58/real/filas_fin.npz',allow_pickle=True); r=json.load(open('C:/tscmp/out/ext_prueba58/RESULTADO.json',encoding='utf8')); y=q['Y'][z['f']]; d=q['dd'][z['f']]
o=np.load('C:/tscmp/out/todos/ENSAMBLES_FILAS_R83.npz'); assert np.array_equal(o['etiquetas'],y); m=0
for n,v in r['auc_ensamble'].items(): k=f'{n}_ens' if f'{n}_ens' in z.files else f'{n}_0'; m=max(m,abs(auc(y,z[k])-v))
print('máxima diferencia en AUC de ensamble',m)
S={'RG':range(101,106)}
for n in ('RG','RG-Sp','RG-R','GRU2eg'):
    p=[1/(1+np.exp(0))*0+z[f'{n}_{s}'] for s in range(101,106)]; print(n,'media',round(np.mean([auc(y,x) for x in p]),5),'ensamble rehecho',round(auc(y,np.mean(p,0)),5))
rng=np.random.default_rng(7); ix=[np.flatnonzero(d==k) for k in np.unique(d)]; D={k:[] for k in ('GRU2eg','RG-Sp','A0','LSTM2eg','GBM6')}
for _ in range(300):
    i=np.concatenate([ix[j] for j in rng.integers(0,58,58)]); a=auc(y[i],z['RG_ens'][i])
    for k in D: D[k].append(a-auc(y[i],z[f'{k}_ens' if f'{k}_ens' in z.files else f'{k}_0'][i]))
for k,v in D.items(): print(k,'ic95 con 300 sorteos',np.percentile(v,[2.5,97.5]).round(5),'guardado',np.round(r['descriptivo_ensambles'][k]['ic95'],5))
