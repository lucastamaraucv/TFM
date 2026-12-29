"""Evalua las redes A, S y Sp del PANEL COMPLETO (10 canales, semilla 20261022, ya entrenadas) sobre las MISMAS 8 192 filas de validacion de la prueba multiescala.
Solo validacion; no abre la prueba. Sirve para comparar a igualdad de filas la mejor version de 1 s con A/sin y A/con (40 canales)."""
import sys, os, glob, json
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch
import brazos as BZ, tia1s_modelo as TM
torch.set_num_threads(2); T = 32
TM.DIR_NPZ = 'C:/datos_tslif/seg_fase0'; pares = TM._npz_lista(); Dp = TM._npz_cargar(pares)
TM.DIR_NPZ = 'C:/datos_tslif/seg_impares'; imp = sorted(os.path.basename(f)[:10] for f in glob.glob('C:/datos_tslif/seg_impares/*.npz')); Di = TM._npz_cargar(imp)
D = {k: np.concatenate([Dp[k], Di[k]]) for k in ('t_ms', 'dia', 'X', 'd1', 'valido1')}
ajeno = (D['t_ms'] // 86_400_000) != D['dia'].astype('datetime64[D]').astype(np.int64)
o = np.lexsort((ajeno, D['t_ms'])); D = {k: v[o] for k, v in D.items()}; unico = np.r_[True, np.diff(D['t_ms']) > 0]; D = {k: v[unico] for k, v in D.items()}
X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
fv = np.load('C:/tscmp/out/multiescala/filas_validacion.npy'); y = S['Y'][fv]; dias = S['dcod'][fv]
assert S['ok'][fv].all() and S['lab'][fv].all(), 'filas de validacion no etiquetadas'
esc = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, esc['mu'], esc['sd'], TM.CLIP_Z, en_sitio=True)
res = {'filas': int(len(fv)), 'dias': int(len(np.unique(dias)))}
for b in ('A', 'S', 'Sp'):
    red = BZ.hacer_red(b, T); red.load_state_dict(torch.load(f'C:/tscmp/out/todos/{b}_s20261022/pesos.pt', map_location='cpu')); red.eval(); out = []
    with torch.inference_mode():
        for a in range(0, len(fv), 1024): out.append(red(TM.ventanas(X, fv[a:a + 1024], T)))
    p = torch.sigmoid(torch.cat(out)).numpy(); res[b] = {'parametros': BZ.parametros(red), 'auc_val_en_filas_multiescala': float(TM.auc(y, p))}
    np.save(f'C:/tscmp/out/multiescala/base10_{b}_prob_validacion.npy', p)
    print(b, res[b], flush=True)
json.dump(res, open('C:/tscmp/out/multiescala/BASE_10_CANALES_en_filas_multiescala.json', 'w'), indent=1)
