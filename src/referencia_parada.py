"""REFERENCIA DESCRIPTIVA (modelo ya entrenado): ROC-AUC de A, S y Sp de 10 canales y 32 s (panel completo, semilla 20261022; los mismos pesos que uso eval_base_en_filas_multiescala.py)
en las 8 192 filas de PARADA de la ventana larga de 5 h. Solo validacion; no abre la prueba. No entra en ninguna decision.
Documenta si el entrenamiento o la seleccion de epoca de esos modelos uso esos dias (se mide, no se supone)."""
import sys, os, glob, json, hashlib
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch
import brazos as BZ, tia1s_modelo as TM
torch.set_num_threads(2); T = 32; SEM = 20261022
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
TM.DIR_NPZ = 'C:/datos_tslif/seg_fase0'; pares = TM._npz_lista(); Dp = TM._npz_cargar(pares)
TM.DIR_NPZ = 'C:/datos_tslif/seg_impares'; imp = sorted(os.path.basename(f)[:10] for f in glob.glob('C:/datos_tslif/seg_impares/*.npz')); Di = TM._npz_cargar(imp)
D = {k: np.concatenate([Dp[k], Di[k]]) for k in ('t_ms', 'dia', 'X', 'd1', 'valido1')}
ajeno = (D['t_ms'] // 86_400_000) != D['dia'].astype('datetime64[D]').astype(np.int64)
o = np.lexsort((ajeno, D['t_ms'])); D = {k: v[o] for k, v in D.items()}; unico = np.r_[True, np.diff(D['t_ms']) > 0]; D = {k: v[unico] for k, v in D.items()}
X = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
nom = np.array([str(n)[:10] for n in S['nombres']]); dd = S['dcod']
fp = np.load('C:/tscmp/out/ventana5h/filas_parada.npy'); assert S['ok'][fp].all() and S['lab'][fp].all(); y = S['Y'][fp]
esc = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, esc['mu'], esc['sd'], TM.CLIP_Z, en_sitio=True)
fv_todos = np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy'); fin = json.load(open('C:/tscmp/out/todos/A_s20261022/FIN.json', encoding='utf-8'))
dias_par = sorted(set(nom[dd[fp]])); dias_fv = sorted(set(nom[dd[fv_todos]]))
res = {'etiqueta': 'referencia descriptiva, modelo ya entrenado (no entra en la decision)', 'filas_parada': int(len(fp)), 'dias_parada_con_filas': dias_par, 'positivos': int(y.sum()),
       'pesos': {}, 'uso_de_estos_dias_por_esos_modelos': {
           'entrenamiento': 'tramo <= 2023-12-10 (todos_los_dias.py): no incluye ningun dia de parada',
           'seleccion_de_epoca': f"SI: la BCE de validacion que eligio la epoca ({fin['mejor_epoca']}) se calculo en 8 192 filas sorteadas de TODOS los dias de desarrollo 2023-12-12..2024-01-13 (out/todos/A_s20261022/filas_validacion.npy); {len(set(dias_par) & set(dias_fv))} de los {len(dias_par)} dias de parada aparecen en esas filas",
           'filas_de_parada_que_estan_en_las_filas_de_seleccion': int(len(np.intersect1d(fp, fv_todos))), 'epoca_elegida': fin['mejor_epoca'], 'epocas_hechas': fin['epocas_hechas'],
           'poblacion': 'esos modelos no usaron la restriccion de cobertura de 5 h; aqui solo se puntua en las filas de parada elegibles'}}
for b in ('A', 'S', 'Sp'):
    ruta = f'C:/tscmp/out/todos/{b}_s{SEM}/pesos.pt'; red = BZ.hacer_red(b, T); red.load_state_dict(torch.load(ruta, map_location='cpu')); red.eval(); out = []
    with torch.inference_mode():
        for a in range(0, len(fp), 1024): out.append(red(TM.ventanas(X, fp[a:a + 1024], T)))
    p = torch.sigmoid(torch.cat(out)).numpy(); res['pesos'][b] = {'ruta': ruta, 'sha256': sha(ruta), 'parametros': BZ.parametros(red), 'auc_en_filas_de_parada': float(TM.auc(y, p))}; print(b, res['pesos'][b], flush=True)
res['escalador_fino'] = {'ruta': 'C:/tscmp/out/todos/A_s20261022/escalado.npz', 'sha256': sha('C:/tscmp/out/todos/A_s20261022/escalado.npz')}
json.dump(res, open('C:/tscmp/out/hibrido5h/REFERENCIA_PARADA.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(res['uso_de_estos_dias_por_esos_modelos'], indent=1, ensure_ascii=False))
