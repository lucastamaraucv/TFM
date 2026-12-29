"""entrenar_retraso.py con un rival mas fuerte: GRU2gm = GRU2g (60, 80) con lectura no lineal (64 GELU) que puede cruzar las dos ramas. La lectura lineal de GRU2g no puede cruzarlas y con retraso eso la perjudica."""
import sys; sys.path[:0] = ['C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import red_micro as RM, torch.nn as nn
def gm(q): r = RM.GRU2(q, (60, 80)); r.s = nn.Sequential(nn.Linear(140, 64), nn.GELU(), nn.Linear(64, 1)); return r
RM.CATALOGO['GRU2gm'] = gm; exec(compile(open('C:/tscmp/ext_micro/entrenar_retraso.py', encoding='utf-8').read(), 'entrenar_retraso.py', 'exec'), {'__name__': '__main__', '__file__': 'entrenar_retraso.py'})
