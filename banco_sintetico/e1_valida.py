"""Validador compartido de las salidas de E1 (lo usan banco_e1.py y evalua_e1.py). Sin dependencias pesadas."""
import json
import math

PUNTOS = (4000, 12500)
LOTE = 32


def valida(r, red, tarea, p, semilla):
    """True solo si el JSON tiene los metadatos esperados, exactamente los dos puntos previstos (sin duplicados), N correcto y métricas finitas en [0, 1]."""
    try:
        if not isinstance(r, dict) or r.get('red') != red or r.get('tarea') != tarea or abs(float(r.get('p')) - p) > 1e-9 or r.get('semilla') != semilla:
            return False
        pts = r.get('puntos')
        if not isinstance(pts, list) or [q.get('pasos') for q in pts] != list(PUNTOS):
            return False
        for q in pts:
            if q.get('N') != q['pasos'] * LOTE:
                return False
            for k in ('acierto_regla', 'acierto_ruidosa', 'auc_ruidosa', 'auc_regla'):
                v = q.get(k)
                if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or v > 1:
                    return False
        return True
    except Exception:
        return False


def leer_valido(f, red, tarea, p, semilla):
    try:
        r = json.load(open(f, encoding='utf-8'))
    except Exception:
        return None
    return r if valida(r, red, tarea, p, semilla) else None
