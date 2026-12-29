"""Fechas, huecos y filas elegibles de los pliegues del walk-forward (solo lectura; no puntua nada)."""
import sys, json
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, tia1s_modelo as TM
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias'])); S = TM.preparar_datos(D, T); del D
nom = S['nombres']; cal = np.asarray(S['t_dia'], np.int64) // 86_400_000; cand = S['ok'] & S['lab']; dd = S['dcod']
F = {'F1': ((0, 43), (44, 58), (59, 87)), 'F2': ((0, 72), (73, 87), (88, 116)), 'F3': ((0, 101), (102, 116), (117, 145))}
out = {'n_dias': len(nom), 'pliegues': {}}
for k, (a, b, c) in F.items():
    r = {}
    for nm, (i, j) in zip(('entrenamiento', 'validacion', 'prueba'), (a, b, c)):
        idx = np.arange(i, j + 1); r[nm] = {'idx': [i, j], 'n_dias': len(idx), 'desde': str(nom[i])[:10], 'hasta': str(nom[j])[:10], 'filas_elegibles': int((cand & np.isin(dd, idx)).sum())}
    r['hueco_dias_calendario_entr_val'] = int(cal[b[0]] - cal[a[1]]); r['hueco_dias_calendario_val_prueba'] = int(cal[c[0]] - cal[b[1]]); out['pliegues'][k] = r
    print(k, json.dumps(r, ensure_ascii=False))
json.dump(out, open('C:/tscmp/out/wf_info_pliegues.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
