"""Igual que entrenar_micro.py, pero la rama de 100 ms llega con 100 ms de RETRASO (los 10 rasgos de la tesis siguen en T). No toca entrenar_micro.py: cambia una linea al vuelo. Mismo uso."""
import sys; F = 'C:/tscmp/ext_micro/entrenar_micro.py'; s = open(F, encoding='utf-8').read(); a = "np.arange(-31, 1)[None], np.arange(-tf + 1, 1)[None]"; assert s.count(a) == 1; sys.argv[0] = F
exec(compile(s.replace(a, "np.arange(-31, 1)[None], np.arange(-tf + 1, 1)[None] - 1"), F, 'exec'), {'__name__': '__main__', '__file__': F})
