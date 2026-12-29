"""Limites duros del servidor cloud (plan PLAN_AUTONOMO_E20_AOC_CLOUD.md): 1 hilo, prioridad BelowNormal, RAM <= 2 GB.
Importar ANTES que numpy/sklearn:  import recursos; recursos.limitar()
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

RAM_MAX_MB = 2048


def limitar():
    """Baja la prioridad del proceso a BelowNormal (Windows) o nice 10 (otros)."""
    import psutil
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 10)
    return p


def ram_mb():
    import psutil
    return psutil.Process().memory_info().rss / 2 ** 20


def vigilar(etiqueta=''):
    """Aborta si el proceso supera RAM_MAX_MB (mejor fallar que ahogar a Java)."""
    m = ram_mb()
    if m > RAM_MAX_MB:
        raise MemoryError(f'{etiqueta}: {m:.0f} MB > {RAM_MAX_MB} MB')
    return m
