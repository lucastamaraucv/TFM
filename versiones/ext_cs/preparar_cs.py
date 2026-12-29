"""Crea los nueve cuantiles por rasgo del codificador fijo, solo con filas de ENTRENAMIENTO. No entrena ni puntua."""
import sys, os; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, entrenar_cs as C, entrenar_r77 as E, tia1s_modelo as TM
if __name__ == '__main__':
    assert not os.path.exists(C.FQ), 'ya existe'; X, S, nom, cand, dd, tr, va = E.cargar(); e = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True)
    f = np.flatnonzero(cand & np.isin(dd, tr)); assert len(f) == 4035089; q = C.cuantiles(X, f); np.save(C.FQ, q); print(np.round(q, 3)); print('tramos por debajo de 0,001:', int((np.diff(q, axis=1) < 1e-3).sum()), 'de 80')
