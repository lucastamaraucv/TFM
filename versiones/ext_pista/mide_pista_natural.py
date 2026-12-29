"""Diseño de la prueba con pista escondida: cuánto se adivina la pista sin mirar lejos y cuánto AUC da cada dosis. No entrena ninguna red."""
import numpy as np, time, os
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import roc_auc_score as A
P='C:/datos_tslif/micro_corte/c3'; q=np.load(P+'/filas_fin.npz',allow_pickle=True); X=np.load(P+'/X21.npy',mmap_mode='r'); ft,fm,Y,dd,nom=q['ft'],q['fm'],q['Y'],q['dd'],q['nom']; r=np.random.default_rng(7); OFI,SV,VT=12,14,15
dias=np.unique(dd[ft]); corte=dias[-20]; a=np.sort(r.choice(ft[dd[ft]<corte],200_000,replace=False)); b=np.sort(r.choice(ft[dd[ft]>=corte],100_000,replace=False)); med=np.median(np.asarray(X[a]),0); print('prueba interna: últimos 20 días de entrenamiento desde',nom[corte])
V=lambda f: np.asarray(X[f[:,None]-np.arange(32)[None]])   # [n, retardo 0..31, 21]
def pistas(W):
    j=11+W[:,11:32,VT].argmax(1); n=np.arange(len(W)); d={f'P{l} flujo del libro hace {l} s':W[:,l,OFI]>med[OFI] for l in (12,20,28)}
    d['C compra/venta en el segundo de más volumen (11-31 s)']=W[n,j,SV]>med[SV]; d['C2 flujo del libro en ese segundo']=W[n,j,OFI]>med[OFI]; return {k:v.astype(int) for k,v in d.items()}, j
Wa,Wb=V(a),V(b); pa,ja=pistas(Wa); pb,jb=pistas(Wb); print('retardo del segundo de más volumen, cuartiles',np.percentile(jb,[0,25,50,75,100]))
for k in pa:
    t=time.time(); f=lambda W,n: W[:,:n].reshape(len(W),-1); s=[]
    for n in (1,11): m=H(max_iter=150,learning_rate=.1,random_state=0).fit(f(Wa,n),pa[k]); s.append(A(pb[k],m.predict_proba(f(Wb,n))[:,1]))
    print(f'{k:58s} positivos {pb[k].mean():.3f} | se adivina con el segundo actual AUC {s[0]:.3f}, con los 11 últimos {s[1]:.3f} | con la etiqueta real AUC {A(Y[b],pb[k]):.4f} | {time.time()-t:.0f} s',flush=True)
z=np.load('C:/tscmp/out/ext_rg_tiempo/pred_c3.npz'); assert np.array_equal(z['f'],fm); i=np.sort(r.choice(len(fm),200_000,replace=False)); p=np.mean([1/(1+np.exp(-z[f'RG_s{s}'][i].astype(float))) for s in (201,202,203)],0); y=Y[fm[i]].astype(int); W=V(fm[i]); pp,_=pistas(W); print('RG sin pista, AUC',round(A(y,p),4))
for k in list(pp)[1:2]+list(pp)[3:4]:
    for d in (.02,.05,.1,.2):
        c=pp[k]; yy=np.where(r.random(len(y))<d,c,y); print(f'{k[:28]:28s} dosis {d:.2f}: AUC sin ver la pista {A(yy,p):.4f} | viéndola {A(yy,(1-d)*p+d*c):.4f} | premio {A(yy,(1-d)*p+d*c)-A(yy,p):+.4f} | pista al azar {A(np.where(r.random(len(y))<d,r.permutation(c),y),(1-d)*p+d*c)-A(np.where(r.random(len(y))<d,r.permutation(c),y),p):+.4f}',flush=True)
