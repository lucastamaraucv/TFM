"""Validador compartido del barrido de cabezas (lo usan banco_barrido.py, barrido_chequea.py y evalua_barrido.py). Sin dependencias pesadas."""
import json
import math

LOTE = 32
PASOS = [625, 3125, 4000, 9375, 12500]
PARAMETROS = {'d32h1': 11052, 'd32h2': 11162, 'd32h4': 11382, 'd32h8': 11822, 'd32h16': 12702}    # medidos antes de lanzar (barrido de DM 32)


def _fin(v):
    return type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1


def valida(r, config, tarea, p, semilla):
    try:
        if r.get('config') != config or r.get('tarea') != tarea or not math.isclose(float(r.get('p')), p, rel_tol=0, abs_tol=1e-9) or r.get('semilla') != semilla:
            return False
        if r.get('parametros') != PARAMETROS[config]:
            return False
        h = int(config.split('h')[1])
        pared = r.get('pared_s')
        if r.get('cabezas') != h or r.get('dk') != 32 // h or type(pared) not in (int, float) or not math.isfinite(pared) or pared < 0:
            return False
        pts = r.get('puntos')
        if [q.get('pasos') for q in pts] != PASOS:
            return False
        return all(q.get('N') == q['pasos'] * LOTE and all(_fin(q.get(k)) for k in ('acierto_regla', 'acierto_ruidosa', 'auc_ruidosa', 'auc_regla')) for q in pts)
    except Exception:
        return False


def leer_valido(f, config, tarea, p, semilla):
    try:
        r = json.load(open(f, encoding='utf-8'))
    except Exception:
        return None
    return r if valida(r, config, tarea, p, semilla) else None
