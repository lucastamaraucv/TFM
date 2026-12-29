"""R64: crea la reserva NUEVA de evaluacion ANTES de entrenar y de evaluar nada.
Reserva = filas elegibles de los 28 dias de validacion MENOS parada (8 192) MENOS indices R43 (200 000) MENOS reserva R53/R54 (200 000) = 453 508 disponibles;
muestra de 200 000 sin reemplazo con semilla 20261227, ordenada. Solo carga archivos <= 2024-01-13 (comprueba el instante maximo). Escribe indices_reserva_r64.npy (queda en el sello).
Uso: python -B -X utf8 preparar_r64.py"""
import sys, os
sys.path[:0] = ['C:/tscmp/ext_r64_ar', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np
import entrenar_r43 as E
SEM_RESERVA, N_RESERVA, T_MAX_MS = 20261227, 200_000, 1_705_190_400_000
SALIDA = 'C:/tscmp/ext_r64_ar/indices_reserva_r64.npy'

if __name__ == '__main__':
    import rutas
    if os.environ.get('TSLIF_RAIZ') or rutas.RAIZ != 'C:/tscmp' or os.path.exists('C:/tscmp/logs_cloud/seg_fase0/LISTADO_GLOBAL_FASE0.json'): sys.exit('ABORTA_PANEL')
    if os.path.exists(SALIDA): sys.exit(f'YA EXISTE {SALIDA}: no se sobrescribe')
    E.HASTA = '2024-01-13'
    X, S, nom, cand, dd, tr, va = E.cargar(); assert len(tr) == 204 and len(va) == 28 and int(S['t'].max()) <= T_MAX_MS
    f_va = np.flatnonzero(cand & np.isin(dd, va)); fv = np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy')
    f43 = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); f54 = np.load('C:/tscmp/ext_r53_r54/indices_reserva_r53_r54.npy')
    assert len(f_va) == 861_700 and all(np.isin(z, f_va).all() for z in (fv, f43, f54))
    assert np.intersect1d(fv, f43).size == 0 and np.intersect1d(fv, f54).size == 0 and np.intersect1d(f43, f54).size == 0
    disp = np.setdiff1d(np.setdiff1d(np.setdiff1d(f_va, fv), f43), f54); assert len(disp) == 453_508, len(disp)
    res = np.sort(np.random.default_rng(SEM_RESERVA).choice(disp, N_RESERVA, replace=False))
    assert not any(np.intersect1d(res, z).size for z in (fv, f43, f54)) and max(nom[S['dcod'][res]].tolist()) <= '2024-01-13' and min(nom[S['dcod'][res]].tolist()) >= '2023-12-12'
    np.save(SALIDA, res); print(f'reserva R64: {len(res):,} filas de {len(disp):,} disponibles | dias {len(np.unique(dd[res]))} | subidas {S["Y"][res].mean():.4f} -> {SALIDA}')
