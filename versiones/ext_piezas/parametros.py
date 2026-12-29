import sys, json; sys.path[:0]=['C:/tscmp/ext_rg_tesis','C:/tscmp/ext_micro','C:/tscmp/ext_cs']
import torch, numpy as np
S=torch.load('C:/tscmp/out/ext_rg_tiempo/c3_RG_s201.pt'); par={}
import red_micro as RM
q9=np.load('C:/datos_tslif/micro_corte/c3/filas_fin.npz',allow_pickle=True)['q9']; RM._qf=lambda: np.load('C:/datos_tslif/micro_corte/c3/qf.npy'); r=RM.CATALOGO['RG'](q9); r.load_state_dict(S)
G={'presente':['w1.','w2.'],'lectura final':['lec.'],'entrada de la memoria al presente':['wc.'],'compuertas y dirección':['us.','ur.','cs.','cr.']}
for t,n in (('ls','1 s'),('lr','100 ms')): G|={f'memoria {n}: entrada':[t+'.wi.',t+'.rho'],f'memoria {n}: olvido':[t+'.wg.',t+'.l0',t+'.Ug'],f'memoria {n}: recurrencia de corriente':[t+'.U'],f'memoria {n}: atención':[t+'.wq',t+'.wk',t+'.wv',t+'.rpb']}
usados=set()
for g,ps in G.items():
    k=[n for n,p in r.named_parameters() if n not in usados and any(n.startswith(x) for x in ps) and not (g.endswith('corriente') and n.endswith('Ug'))]; usados|=set(k); par[g]=sum(dict(r.named_parameters())[n].numel() for n in k)
    print(g,par[g],[(n,tuple(dict(r.named_parameters())[n].shape)) for n in k])
tot=sum(p.numel() for p in r.parameters()); print('suma',sum(par.values()),'total',tot,'sobran',[n for n,_ in r.named_parameters() if n not in usados]); assert sum(par.values())==tot==57819
print('codigo fijo', r.lo.shape, r.an.shape, r.lof.shape, 'lec', r.lec.weight.shape); json.dump(par,open('C:/tscmp/out/ext_piezas/PARAMETROS.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print({t:[round(float(x),3) for x in (np.log(.5)/np.log(1/(1+np.exp(-getattr(r,t).l0.detach().numpy())))*dt)] for t,dt in (('ls',1.),('lr',.1))})
