"""RG-Sp-SM (control sin memoria) y RG-R-SM (pesos fijos sin memoria). Usan el mismo cambio de ext_memoria/sin_memoria.py, sin tocarlo."""
import sys; sys.path[:0] = ['C:/tscmp/ext_memoria', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs']
import sin_memoria as SM, red_micro as RM
RM.CATALOGO |= {'RG-Sp-SM': lambda q: SM.quitar(RM.CATALOGO['RG-Sp'](q)), 'RG-R-SM': lambda q: SM.quitar(RM.CATALOGO['RG-R'](q))}
NPAR = {'RG-Sp-SM': 57803, 'RG-R-SM': 54531, 'RG-R': 54531}
