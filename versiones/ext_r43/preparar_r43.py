"""R43: construye y guarda los indices de evaluacion (antes de entrenar; se sellan). Comprueba los tamanos exigidos. Solo dias <= 2024-01-14."""
import sys, numpy as np
sys.path[:0] = ['C:/tscmp/ext_r43']
import entrenar_r43 as E
X, S, nom, cand, dd, tr, va = E.cargar()
f_tr, f_va = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr, va)); fv = np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy'); comp = np.setdiff1d(f_va, fv)
fe = np.sort(np.random.default_rng(20261218).choice(comp, 200_000, replace=False))
cond = {'dias_entrenamiento==204': len(tr) == 204, 'dias_validacion==28': len(va) == 28, 'elegibles_val==861700': len(f_va) == 861700, 'parada_unicas==8192': len(np.unique(fv)) == 8192 and len(fv) == 8192,
        'parada_en_elegibles': np.isin(fv, f_va).all(), 'complemento==853508': len(comp) == 853508, 'muestra_unica==200000': len(np.unique(fe)) == 200_000, 'interseccion_con_parada==0': np.intersect1d(fe, fv).size == 0,
        'dias_representados==28': len(np.unique(dd[fe])) == 28, 'ningun_dia_posterior_a_2024-01-13': max(nom[dd[fe]].tolist()) <= '2024-01-13'}
print(cond); assert all(cond.values()), 'COMPROBACION FALLIDA'
np.save('C:/tscmp/ext_r43/indices_evaluacion_r43.npy', fe); print('PREPARAR_OK', len(fe))
