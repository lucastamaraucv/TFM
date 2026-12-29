import numpy as np
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as H
P='C:/datos_tslif/micro_corte/c3'; q=np.load(P+'/filas_fin.npz',allow_pickle=True); X=np.load(P+'/X21.npy',mmap_mode='r'); ft,fm,Y=q['ft'],q['fm'],q['Y']; r=np.random.default_rng(8)
a=np.sort(r.choice(ft,300_000,replace=False)); o=np.asarray(X[a])[:,12]; print('flujo del libro escalado, percentiles 0,1 1 50 99 99,9:',np.round(np.percentile(o,[.1,1,50,99,99.9]),2)); 
for m in (1.5,2,2.5,3,4): print('|valor| >=',m,'en',round(100*float((np.abs(o)>=m).mean()),3),'% de los segundos')
z=np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); i=np.sort(r.choice(len(fm),200_000,replace=False)); p=np.mean([1/(1+np.exp(-z[f'RG_s{s}'][i].astype(float))) for s in (201,202,203)],0); y=Y[fm[i]].astype(int); b=r.integers(0,2,len(y))
for d in (.03,.05,.1,.15,.2):
    yy=np.where(r.random(len(y))<d,b,y); s0,s1=A(yy,p),A(yy,(1-d)*p+d*b); print(f'moneda independiente, dosis {d:.2f}: sin verla {s0:.4f} | viéndola {s1:.4f} | premio {s1-s0:+.4f}')
