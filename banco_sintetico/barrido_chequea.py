"""Comprueba que la salida de una corrida del barrido existe y es válida. Uso: python barrido_chequea.py config tarea p semilla. Código 0 si es válida."""
import sys

sys.path.insert(0, 'C:/tscmp/sintetico_15-12')
import barrido_valida as V

config, tarea, p, semilla = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
ok = V.leer_valido(f'C:/tscmp/out/banco_escala_15-12/barrido/{config}_{tarea}_p{p:.2f}_s{semilla}.json', config, tarea, p, semilla) is not None
sys.exit(0 if ok else 1)
