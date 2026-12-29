"""R53/R54: crea la reserva NUEVA de evaluacion ANTES de entrenar y de evaluar nada (prerregistro, «Reglas comunes»).
Reserva = filas elegibles de los 28 dias de validacion MENOS las 8 192 filas de parada de A original MENOS los 200 000 indices de R43 (que reutilizan R47 y R46);
muestra de 200 000 sin reemplazo con semilla 20261221, ordenada. Solo lee dias <= 2024-01-14. Escribe indices_reserva_r53_r54.npy (queda dentro del sello).
Uso: python -B -X utf8 preparar_r53_r54.py"""
import sys, os
sys.path[:0] = ['C:/tscmp/ext_r53_r54', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np
import entrenar_r43 as E
SEM_RESERVA, N_RESERVA = 20261221, 200_000
SALIDA = 'C:/tscmp/ext_r53_r54/indices_reserva_r53_r54.npy'

if __name__ == '__main__':
    import rutas
    if os.environ.get('TSLIF_RAIZ') or rutas.RAIZ != 'C:/tscmp' or os.path.exists('C:/tscmp/logs_cloud/seg_fase0/LISTADO_GLOBAL_FASE0.json'): sys.exit('ABORTA_PANEL')
    if os.path.exists(SALIDA): sys.exit(f'YA EXISTE {SALIDA}: no se sobrescribe')
    X, S, nom, cand, dd, tr, va = E.cargar(); assert len(tr) == 204 and len(va) == 28
    f_va = np.flatnonzero(cand & np.isin(dd, va)); fv = np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy'); f43 = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy')
    assert len(f_va) == 861_700 and len(fv) == 8_192 and len(f43) == 200_000 and np.isin(fv, f_va).all() and np.isin(f43, f_va).all() and np.intersect1d(fv, f43).size == 0
    disp = np.setdiff1d(np.setdiff1d(f_va, fv), f43); assert len(disp) == 861_700 - 8_192 - 200_000, len(disp)
    res = np.sort(np.random.default_rng(SEM_RESERVA).choice(disp, N_RESERVA, replace=False))
    assert np.intersect1d(res, fv).size == 0 and np.intersect1d(res, f43).size == 0 and max(nom[S['dcod'][res]].tolist()) <= '2024-01-13' and min(nom[S['dcod'][res]].tolist()) >= '2023-12-12'
    np.save(SALIDA, res); print(f'reserva: {len(res):,} filas de {len(disp):,} disponibles | dias {len(np.unique(dd[res]))} | subidas {S["Y"][res].mean():.4f} -> {SALIDA}')
