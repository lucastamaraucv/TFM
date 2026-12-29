"""Crea los indices del cribado (119 386 filas) y los cuantiles del presente. No entrena ni puntua."""
import sys, os
sys.path[:0] = ['C:/tscmp/ext_ctx']
import entrenar_ctx as C, numpy as np, tia1s_modelo as TM, entrenar_r77 as E, preparar_r77 as PR
FI, FQ = 'C:/tscmp/ext_ctx/indices_cribado_ctx.npy', 'C:/tscmp/ext_ctx/cuantiles_ctx.npy'


def indices(cand, dd, va):
    f_va = np.flatnonzero(cand & np.isin(dd, va)); usados = [np.load(f) for f in PR.GRUPO_A + [PR.SALIDA]]; u = np.concatenate(usados)
    assert len(f_va) == 861700 and len(u) == len(np.unique(u)) == 742314 and np.isin(u, f_va).all(); r = np.setdiff1d(f_va, u); assert len(r) == 119386 and len(np.unique(dd[r])) == 28; return r


if __name__ == '__main__':
    assert not os.path.exists(FI) and not os.path.exists(FQ), 'ya existen'
    X, S, nom, cand, dd, tr, va = E.cargar(); r = indices(cand, dd, va); e = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True)
    q = C.cuantiles(X, np.flatnonzero(cand & np.isin(dd, tr))); np.save(FI, r); np.save(FQ, q); print('cribado', len(r), 'dias', len(np.unique(dd[r])), 'huella', PR.huella(r)); print(np.round(q, 3)); print('tramos vacios', int((np.diff(q, axis=1) <= 1e-6).sum()), 'de 40')
