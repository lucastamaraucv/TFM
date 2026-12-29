"""Validador compartido de E2 (lo usan e2_tanda.sh vía evalua_e2.py y el propio evaluador). Sin dependencias pesadas."""
import json
import math

LOTE = 32


def _fin(v):
    return type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1


def valida_atencion(r, tarea, p, semilla):
    """Corrida de 4 000 pasos del banco: metadatos, pasos y métricas finitas en [0, 1] (incluye las pruebas de pesos uniformes y permutados)."""
    try:
        if r.get('red') != 'atencion' or r.get('tarea') != tarea or not math.isclose(float(r.get('p')), p, rel_tol=0, abs_tol=1e-9) or r.get('semilla') != semilla or r.get('pasos') != 4000:
            return False
        if not all(_fin(r.get(k)) for k in ('acierto_regla', 'acierto_ruidosa', 'auc_ruidosa', 'auc_regla')):
            return False
        return all(isinstance(r.get(k), dict) and _fin(r[k].get('acierto_regla')) for k in ('uniforme', 'permutada'))
    except Exception:
        return False


def valida_curva(r, red, p, semilla):
    """Corrida de la curva de tamaño de muestra: cinco puntos de control 625, 3125, 4000, 9375 y 12 500 pasos, con N correcto y métricas finitas."""
    try:
        if r.get('red') != red or r.get('tarea') != 'posicional' or not math.isclose(float(r.get('p')), p, rel_tol=0, abs_tol=1e-9) or r.get('semilla') != semilla:
            return False
        pts = r.get('puntos')
        if [q.get('pasos') for q in pts] != [625, 3125, 4000, 9375, 12500]:
            return False
        return all(q.get('N') == q['pasos'] * LOTE and all(_fin(q.get(k)) for k in ('acierto_regla', 'acierto_ruidosa', 'auc_ruidosa', 'auc_regla')) for q in pts)
    except Exception:
        return False


def leer(f):
    try:
        return json.load(open(f, encoding='utf-8'))
    except Exception:
        return None
