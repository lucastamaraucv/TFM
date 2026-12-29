import sys; sys.path[:0]=['C:/tscmp/ext_r77_pg1','C:/tscmp/ext_r53_r54','C:/tscmp/ext_r43','C:/tscmp/src','C:/tscmp/codigo/cloud','C:/tscmp/codigo/web_monitor']
import numpy as np, glob, os
q=np.load('C:/datos_tslif/micro_prep/filas_fin.npz',allow_pickle=True); n=len(q['dd']); kf=q['kf']; dd=q['dd']; g=(kf-dd.astype(np.int64)*864001)//10
print('panel hasta 13/01:',n,'último día',q['nom'][dd[-1]],'segundos finales',g[-4:],'días',dd[-4:])
import tia1s_modelo as TM   # solo tiempos y días del 13/01 y el 14/01 (este último no es de prueba)
for c in ('seg_fase0','seg_impares'):
    for d in ('2024-01-13','2024-01-14'):
        f=f'C:/datos_tslif/{c}/{d}.npz'
        if os.path.exists(f): z=np.load(f,allow_pickle=True); k=[x for x in z.files if 't' in x.lower()][:3]; t=z['t_ms'] if 't_ms' in z.files else z[k[0]]; print(c,d,z.files[:6],len(t),t[0],t[-1],'(ms del día siguiente)' if t[-1]%86400000==0 else '')
