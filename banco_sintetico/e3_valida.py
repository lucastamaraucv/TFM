"""Validador compartido de E3 (lo usan banco_e3.py, e3_chequea.py y evalua_e3.py). Sin dependencias pesadas."""
import json
import math

SEMILLAS = (20261022, 20262022, 20263022)
PARAMETROS = {'lstm': 11569, 'gru': 11341}
TAREAS = ('contenido', 'ultimo')
SALIDA = 'C:/tscmp/out/banco_memoria_sintetico/e3'


def _fin(v):
    return type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1


def valida(r, red, tarea, semilla):
    try:
        if r.get('red') != red or r.get('tarea') != tarea or r.get('semilla') != semilla or r.get('pasos') != 4000 or r.get('parametros') != PARAMETROS[red]:
            return False
        pared = r.get('pared_s')
        perdida = r.get('perdida_final')
        return _fin(r.get('acierto_ultima')) and type(pared) in (int, float) and math.isfinite(pared) and pared >= 0 and type(perdida) in (int, float) and math.isfinite(perdida) and perdida >= 0
    except Exception:
        return False


def leer_valido(f, red, tarea, semilla):
    try:
        r = json.load(open(f, encoding='utf-8'))
    except Exception:
        return None
    return r if valida(r, red, tarea, semilla) else None
