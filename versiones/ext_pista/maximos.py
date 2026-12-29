"""Máximo real de los cuatro canales de las monedas, en todos los segundos que alguna ventana puede leer."""
import numpy as np
P='C:/datos_tslif/micro_corte/c3'; q=np.load(P+'/filas_fin.npz',allow_pickle=True); X=np.load(P+'/X21.npy',mmap_mode='r'); f=np.unique(np.concatenate([q['ft'],q['fp'],q['fm']])); u=np.zeros(len(X),bool)
for k in range(11,32): u[f-k]=True
print('segundos leídos',int(u.sum())); C=(12,14,6,4); mx=np.zeros(4); n=np.zeros((4,3),np.int64)
for a in range(0,len(X),1_000_000):
    v=np.abs(np.asarray(X[a:a+1_000_000])[u[a:a+1_000_000]][:,C])
    if len(v): mx=np.maximum(mx,v.max(0)); n+=np.stack([(v>=t).sum(0) for t in (2.5,2.75,3.)],1)
for c,m,k in zip(('ofi','sv','tfi','obi'),mx,n): print(c,'máximo',round(float(m),3),'| casos >=2,5:',k[0],'>=2,75:',k[1],'>=3:',k[2])
