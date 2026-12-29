"""Pruebas del veredicto, del orden y del sorteo. No entrenan nada."""
import sys; sys.path.insert(0, 'C:/tscmp/ext_pista')
import numpy as np, evaluar_pista as E, lanzar_pista as Z, monedas as M
v = E.veredicto; bien = [.01]*5; n = 0
for esp, arg in (('EXITO', (.8, .4, .01, bien, (.005, .015))), ('EXITO', (.9, .6, .0066, bien, (.003, .01))), ('EMPATE', (.8, .79, .0002, [.001, -.001, .001, -.001, .001], (-.001, .001))), ('EMPATE', (.8, .9, -.002, [-.002]*5, (-.003, -.001))), ('EMPATE', (.8, .7, .003, bien, (.001, .005))), ('FRACASO', (.1, .0, .002, bien, (.001, .003))), ('FRACASO', (.2, .9, -.015, [-.01]*5, (-.02, -.01))), ('SIN CONCLUSION', (.4, .1, .006, bien, (.004, .008))), ('SIN CONCLUSION', (.6, .3, .006, [.01, .01, .01, -.01, -.01], (.001, .008))), ('SIN CONCLUSION', (.6, .3, .006, bien, (-.001, .01)))): assert v(*arg) == esp, (esp, arg, v(*arg)); n += 1
q = Z.COLA('1'); assert len(q) == len(set(q)) == 55 and len(Z.COLA('2')) == 30; n += 1
f = np.arange(1, 50_001)*37; b, L = M.sorteo(f, 3); i = np.random.default_rng(0).permutation(len(f)); b2, L2 = M.sorteo(f[i], 3); assert np.array_equal(b[i], b2) and np.array_equal(L[i], L2) and L.min() == 11 and L.max() == 31; n += 1
c = np.array([-1., 0., 1.]); assert M.cual(np.array([-2., -.5, .5, 2.]), c, 3).tolist() == [0, 1, 2, 3] and M.cual(np.array([5.]), c, 2).tolist() == [0]; n += 1
x = np.zeros((4, 32, 21), np.float32); M.esconder(x, f[:4], 3); assert (x != 0).sum() == 16 and all(x[k, 31 - L[k, m], M.CANALES[m]] == (M.ALTO if b[k, m] else -M.ALTO) for k in range(4) for m in range(4)); n += 1
print(n, 'pruebas bien')
