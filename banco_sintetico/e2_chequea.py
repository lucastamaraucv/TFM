"""Comprueba que la salida de una corrida de E2 existe y es válida. Uso: python e2_chequea.py banco|curva red tarea p semilla. Código 0 si es válida."""
import sys

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import e2_valida as V

tipo, red, tarea, p, semilla = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
SAL = 'C:/tscmp/out/banco_escala_15-12'
if tipo == 'curva':
    r = V.leer(f'{SAL}/curva_n/{red}_{tarea}_p{p:.2f}_s{semilla}.json'); ok = r is not None and V.valida_curva(r, red, p, semilla)
else:
    r = V.leer(f'{SAL}/{red}_{tarea}_p{p:.2f}_s{semilla}.json'); ok = r is not None and V.valida_atencion(r, tarea, p, semilla)
sys.exit(0 if ok else 1)
