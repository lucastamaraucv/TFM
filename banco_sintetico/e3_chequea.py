"""Comprueba que la salida de una corrida de E3 existe y es válida. Uso: python e3_chequea.py red tarea semilla. Código 0 si es válida."""
import sys

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import e3_valida as V

red, tarea, semilla = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.exit(0 if V.leer_valido(f'{V.SALIDA}/{red}_{tarea}_s{semilla}.json', red, tarea, semilla) is not None else 1)
