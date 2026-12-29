"""Días de desarrollo de 2023 con la forma exacta de los archivos del grabador, para las pruebas y el ensayo. Nunca días posteriores al 10/12/2023.
Los escribe la propia clase BaseDatos de grabador_100ms.py: mismo esquema, mismo empaquetado, mismo cierre y misma huella."""
import os, sys, types
import numpy as np
import entradas_rg as E
from reglas_rg import MS_DIA, SEG_DIA, inicio_ms

ULTIMO_DESARROLLO, MICRO100 = '2023-12-10', 'C:/datos_tslif/micro100'


def grabador():
    """El módulo del grabador. Falta `websockets` en este entorno: se pone un sustituto vacío, porque aquí no se conecta a nada."""
    if 'websockets' not in sys.modules:
        for n in ('websockets', 'websockets.asyncio', 'websockets.asyncio.client'): sys.modules[n] = types.ModuleType(n)
        sys.modules['websockets.asyncio.client'].connect = None
    import grabador_100ms as GR; return GR


def dias_desarrollo():
    with np.load(E.PREP + 'filas_fin.npz') as z: return [str(d) for d in z['nom'] if d <= ULTIMO_DESARROLLO]


def historico(dia):
    assert dia <= ULTIMO_DESARROLLO, 'solo días de desarrollo'
    f = next(p for c in ('seg_fase0', 'seg_impares') if os.path.exists(p := f'C:/datos_tslif/{c}/{dia}.npz'))
    with np.load(f) as z: H = {k: z[k] for k in ('T', 'X', 'mid', 'bid', 'ask', 'd1', 'valido1')}
    assert np.array_equal(H['T'], inicio_ms(dia) + 1000*np.arange(SEG_DIA + 1)); return H, np.load(f'{MICRO100}/{dia}.npy', mmap_mode='r')


def escribir_dia(carpeta, dia, segundos=SEG_DIA):
    """btc_100ms_<dia>.sqlite cerrado y con su huella anotada en SHA256_dias.txt. El segundo 24:00:00 va al archivo del día siguiente, como en el grabador."""
    GR = grabador(); GR.poner_carpeta(carpeta); H, A = historico(dia); A = np.asarray(A); db = GR.BaseDatos(); n1 = GR.RV.NOMBRES; lote = []
    for g in range(min(segundos, SEG_DIA) + (segundos == SEG_DIA)):
        X = np.full((10, 14), np.nan, np.float32); a = max(0, 9 - 10*g); X[a:] = A[10*g - 9 + a:10*g + 1]
        lote.append(('fila', {'t_ms': int(H['T'][g]), 'mid': H['mid'][g], 'bid': H['bid'][g], 'ask': H['ask'][g], 'edad': None, 'pe60': 0.123, 'tramos': X, 'ok': True, 'n_libro': None, 'n_trades': None, 'n_solo_una': None,
                              **{k: H['X'][g, i] for i, k in enumerate(n1)}, 'objetivos': [{'t_ms': int(H['T'][g - 1]), 'h': 1, 'd': H['d1'][g - 1], 'valido': H['valido1'][g - 1]}] if g else []}))
        if len(lote) == 5000: db.escribir(lote); lote = []
    db.escribir(lote)
    if dia in db.cn: db.cerrar_dia(dia)
    db.cerrar(); return GR.RUTA_DIA(dia)
