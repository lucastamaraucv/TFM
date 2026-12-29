"""ext_cs/entrenar_cs.py sin cambios de receta; solo cambia la red (red_ctrl) y la carpeta de salida. Uso: entrenar_ctrl.py <CS-S|CS-Sp> <semilla> [epocas_humo]"""
import sys; sys.path[:0] = ['C:/tscmp/ext_cs_ctrl', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']; F = 'C:/tscmp/ext_cs/entrenar_cs.py'; s = open(F, encoding='utf-8').read()
for a, b in (('red_cs as N', 'red_ctrl as N'), ('OUT, EPOCAS, HILOS, FQ = K.O,', "OUT, EPOCAS, HILOS, FQ = 'C:/tscmp/out/ext_cs_ctrl',")): assert s.count(a) == 1, a; s = s.replace(a, b)
sys.argv[0] = F; exec(compile(s, F, 'exec'), {'__name__': '__main__', '__file__': F})
