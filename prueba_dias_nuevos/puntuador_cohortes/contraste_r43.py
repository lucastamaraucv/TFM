"""El puntuador nuevo debe dar las mismas probabilidades que el evaluador antiguo en las mismas filas de R43 (validación)."""
import sys; sys.path[:0]=['C:/tscmp/puntuador_cohortes','C:/tscmp/ext_cs','C:/tscmp/ext_ctx']
import numpy as np, reglas as G, puntuar as P, comun_cs, evaluar_cs as V, entrenar_r77 as E, os, torch
torch.set_num_threads(4)
X,S,nom,cand,dd,tr,va=E.cargar(); f=np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); t=np.asarray(S['t'],np.int64)[f]; Y=S['Y'][f]; del X
D,dias=P.datos_ensayo(); D['X']=np.hstack([D['X'],G.rehacer_pe60(D['t'],D['mid'])[:,None]]); fe,y,inf=G.elegibles(D['t'],D['X'],D['d1'],D['valido1'],dias)
c,i,j=np.intersect1d(t,D['t'][fe],return_indices=True); print('filas de R43',len(t),'| también elegibles con las reglas de la cohorte',len(c),'| etiqueta igual',bool((Y[i]==y[fe][j]).all()))
g=np.random.default_rng(3).choice(len(c),3000,replace=False); H=P.huellas('04-12'); e=np.load(P.ESC)
for n,s in (('S',20261022),('Sp',20263022)):
    r=P.cargar_red(n,s); w=D['X'][fe[j[g]][:,None]+np.arange(-31,1)]; v=np.clip(np.nan_to_num((w-e['mu'])/e['sd'],nan=0.,posinf=10.,neginf=-10.),-10,10).astype(np.float32)
    with torch.inference_mode(): p=torch.sigmoid(r(torch.from_numpy(v))).numpy()
    q=np.load(f'C:/tscmp/out/ext_rg_tesis/pred_tesis/todos_{n}_s{s}.npy')[i[g]]; print(n,s,'diferencia máxima',float(np.abs(p-q).max()))
