"""entrenar_micro.py con las redes de redes_rg.py y salidas propias. Mismo uso y misma receta."""
import sys; sys.path[:0] = ['C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']; import redes_rg; F = 'C:/tscmp/ext_micro/entrenar_micro.py'; s = open(F, encoding='utf-8').read(); a, b = "'C:/tscmp/out/ext_micro'", 'C:/tscmp/ext_micro/REGISTRO'; assert s.count(a) == 1 and s.count(b) == 2; sys.argv[0] = F
exec(compile(s.replace(a, "'C:/tscmp/out/ext_rg_tesis'").replace(b, 'C:/tscmp/ext_rg_tesis/REGISTRO'), F, 'exec'), {'__name__': '__main__', '__file__': F})
