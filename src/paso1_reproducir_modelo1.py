"""Paso 1 - Reproducir el modelo 1 (red con atencion) sobre las MISMAS filas y comprobar los datos.

Puertas: (a) huella SHA-256 de los datos igual a la del manifiesto del modelo 1; (b) mu/sd del escalado iguales; (c) AUC de prueba igual a metricas.json.
Salida: C:/tscmp/out/modelo1_test.npz (filas de prueba, etiquetas, dias, puntuaciones de la red con atencion) y paso1.json
"""
import sys, os, json, time
CLOUD = 'C:/tscmp/codigo/cloud'
sys.path.insert(0, CLOUD)
sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np
import torch
import tia1s_modelo as TM

M1 = 'C:/datos_tslif/tia1s/modelo_1'
OUT = 'C:/tscmp/out'
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
man = json.load(open(M1 + '/manifiesto.json', encoding='utf-8'))
cfg = json.load(open(M1 + '/config.json', encoding='utf-8'))
met = json.load(open(M1 + '/metricas.json', encoding='utf-8'))
esc = json.load(open(M1 + '/escalado.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}
T = int(P['T']); sem = int(P['semilla'])
torch.set_num_threads(8)
print('parametros:', {k: P[k] for k in ('dias', 'epocas', 'T', 'ventanas', 'lote', 'semilla', 'n_val', 'n_prueba_max')}, flush=True)

dias_fn, cargar_fn = TM.fuente_datos('npz')
todos = dias_fn()
sel = TM.elegir_dias(todos, P['dias'])
print(f'dias disponibles {len(todos)} | seleccionados {len(sel)} | {str(sel[0])[:10]} -> {str(sel[-1])[:10]}', flush=True)
print('dias coinciden con el manifiesto:', [str(d)[:10] for d in sel] == man['datos']['dias'], flush=True)

t_c = time.time()
D = cargar_fn(sel, progreso=lambda k, n: print(f'  cargados {k}/{n} dias ({time.time()-t_c:.0f}s)', flush=True) if k % 20 == 0 else None)
X = np.ascontiguousarray(D['X'], dtype=np.float32)
print(f'cargados {len(X):,} segundos en {time.time()-t_c:.0f}s', flush=True)
huella = TM.sha_bytes(np.asarray(D['t_ms'], np.int64), X, np.asarray(D['d1'], np.float32), np.asarray(D['valido1'], bool))
print('filas manifiesto:', man['datos']['n_filas'], '| filas aqui:', len(X), flush=True)
print('SHA datos manifiesto:', man['datos']['sha256_t_ms_X_d1_valido1'], flush=True)
print('SHA datos aqui      :', huella, flush=True)
datos_identicos = huella == man['datos']['sha256_t_ms_X_d1_valido1']
print('DATOS IDENTICOS (SHA-256):', datos_identicos, flush=True)

S = TM.preparar_datos(D, T)
obi_crudo = np.asarray(D['X'][:, TM.I_OBI], np.float32).copy()
del D
nd = len(S['nombres'])
tr_d, va_d, te_d, emb = TM.dividir_dias(nd, S['t_dia'])
cand = S['ok'] & S['lab']
dd = S['dcod']
f_tr, f_va, f_te = (np.flatnonzero(cand & np.isin(dd, x)) for x in (tr_d, va_d, te_d))
print(f'ventanas etiquetadas: entreno {len(f_tr):,} validacion {len(f_va):,} prueba {len(f_te):,} | embargo {emb}', flush=True)
print('dias prueba coinciden:', [S['nombres'][k] for k in te_d] == met['dias_prueba'], '| n_prueba_total coincide:', len(f_te) == met['n_prueba_total'], flush=True)

rng = np.random.default_rng(sem)
mu, sd = TM.ajustar_escalado(X, f_tr, rng)
dmu = float(np.max(np.abs(mu - np.array(esc['mu'], np.float32))))
dsd = float(np.max(np.abs(sd - np.array(esc['sd'], np.float32))))
print(f'escalado: max|mu-mu_modelo1| = {dmu:.3e} | max|sd-sd_modelo1| = {dsd:.3e}', flush=True)
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)

# Reproducir la secuencia de sorteos del modelo 1 para obtener las MISMAS filas de prueba
fv = np.sort(rng.choice(f_va, min(int(P['n_val']), len(f_va)), replace=False))
nv = min(int(P['ventanas']), len(f_tr))
for _ in range(int(met['epocas_hechas'])):
    rng.choice(f_tr, nv, replace=False)
fte = f_te if len(f_te) <= int(P['n_prueba_max']) else np.sort(rng.choice(f_te, int(P['n_prueba_max']), replace=False))
yte = S['Y'][fte].astype(int)
print(f'prueba: {len(fte):,} filas (metricas.json: {met["n_prueba"]:,}) | frac_sube {yte.mean():.5f} (metricas: {met["frac_sube_prueba"]:.5f})', flush=True)

torch.manual_seed(sem)
red = TM.hacer_red(T)
est = torch.load(M1 + '/pesos.pt', map_location='cpu')
red.load_state_dict(est)
red.eval()
t_p = time.time()
p_tia = TM.predecir(red, X, fte, T)
print(f'prediccion modelo 1: {time.time()-t_p:.0f}s', flush=True)
A = TM.auc(yte, p_tia)
A_obi = TM.auc(yte, obi_crudo[fte].astype(np.float64))
print(f'AUC prueba modelo 1 (aqui)      : {A:.10f}', flush=True)
print(f'AUC prueba modelo 1 (metricas)  : {met["auc_prueba"]:.10f}', flush=True)
print(f'AUC regla OBI (aqui / metricas) : {A_obi:.10f} / {met["auc_obi"]:.10f}', flush=True)
reproduce = abs(A - met['auc_prueba']) < 1e-6
print('REPRODUCE AUC MODELO 1 (tol 1e-6):', reproduce, flush=True)

np.savez_compressed(OUT + '/modelo1_test.npz', fte=fte, yte=yte, dia=dd[fte], p_tia=p_tia, obi=obi_crudo[fte])
res = {'datos_identicos_sha256': bool(datos_identicos), 'sha_aqui': huella, 'sha_manifiesto': man['datos']['sha256_t_ms_X_d1_valido1'],
       'dmu_max': dmu, 'dsd_max': dsd, 'n_prueba': int(len(fte)), 'auc_aqui': float(A), 'auc_metricas': float(met['auc_prueba']),
       'auc_obi_aqui': float(A_obi), 'auc_obi_metricas': float(met['auc_obi']), 'reproduce_auc': bool(reproduce),
       'tiempo_s': round(time.time() - t0, 1), 'torch': torch.__version__}
json.dump(res, open(OUT + '/paso1.json', 'w', encoding='utf-8'), indent=1)
print('FIN paso 1', json.dumps(res), flush=True)
