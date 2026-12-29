"""Cuentas descriptivas añadidas después del resultado, con las predicciones guardadas y los mismos sorteos: red con atención, control y base con datos de 100 ms entre sí. No estaban en 00_regla.md."""
import sys; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np, json, tia1s_modelo as TM; from evaluar_cs import matriz_dias
z = np.load('C:/tscmp/out/ext_prueba58/predicciones.npz'); q = np.load('C:/datos_tslif/micro_prueba58/real/filas_fin.npz', allow_pickle=True); f = z['f']; y = q['Y'][f].astype(np.float64); dp = np.searchsorted(np.unique(q['dd'][f]), q['dd'][f]); r = np.random.default_rng(20261201); W = np.stack([np.bincount(r.integers(0, 58, 58), minlength=58) for _ in range(10_000)]).astype(float); G, a = {}, {}
for k in [f'{n}100_{s}' for n in ('A', 'S', 'Sp') for s in ('ens', 20261022, 20262022, 20263022, 20264022, 20265022)]:
    U, u, v = matriz_dias(z[k].astype(np.float64), y, dp, 58); a[k] = float(TM.auc(y, z[k])); G[k] = ((W @ U)*W).sum(1)/((W @ u)*(W @ v))
R = {}
for n in ('Sp', 'S'):
    s = [20261022, 20262022, 20263022, 20264022, 20265022]; d = [a[f'A100_{x}'] - a[f'{n}100_{x}'] for x in s]
    R[f'A100 - {n}100'] = {'ensamble': a['A100_ens'] - a[f'{n}100_ens'], 'ensamble_ic95': np.percentile(G['A100_ens'] - G[f'{n}100_ens'], (2.5, 97.5)).tolist(), 'media': float(np.mean(d)), 'media_ic95': np.percentile(np.mean([G[f'A100_{x}'] - G[f'{n}100_{x}'] for x in s], 0), (2.5, 97.5)).tolist(), 'por_semilla': d}
json.dump(R, open('C:/tscmp/out/ext_prueba58/EXTRA_DESCRIPTIVO.json', 'w'), indent=1); print(json.dumps(R, indent=1))
