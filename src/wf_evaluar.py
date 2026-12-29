"""Walk-forward ligero: evaluacion de la prueba de cada pliegue (F1, F2 entrenados; F3 = corte de V2 con las redes de semilla 20261022 reutilizadas).
Segun PREREG_WF_WALKFORWARD_LIGERO.md: AUC por modelo y pliegue sobre 100 000 filas de prueba (sorteo reproducible, semilla 20261130, orden ascendente, identicas para A, S y Sp),
diferencias A-S y A-Sp con IC95 por bootstrap pareado por dias (10 000 replicas, semilla 20261130) y media descriptiva de las tres diferencias. Sin umbral ni decision.
GUARDA: no se ejecuta si falta el FIN.json de alguna de las seis redes (no se mira ninguna prueba antes de terminar los seis entrenamientos).
Uso: python wf_evaluar.py [hilos]"""
import sys, os, json, time, hashlib
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch
import brazos as BZ
import tia1s_modelo as TM
HILOS = int(sys.argv[1]) if len(sys.argv) > 1 else 8; torch.set_num_threads(HILOS)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
SEM = 20261022; BRAZOS = ('A', 'S', 'Sp'); SEM_MUESTREO = 20261130; B_BOOT = 10000; OUT = 'C:/tscmp/out/wf'
PRUEBA = {'F1': (59, 87), 'F2': (88, 116)}
faltan = [f'{p}/{b}' for p in PRUEBA for b in BRAZOS if not os.path.exists(f'{OUT}/{p}/{b}_s{SEM}/FIN.json')]
if faltan: sys.exit(f'FALTAN ENTRENAMIENTOS (no se evalua ninguna prueba): {faltan}')
T = 32; cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias'])); X0 = np.ascontiguousarray(D['X'], dtype=np.float32); S = TM.preparar_datos(D, T); del D
cand = S['ok'] & S['lab']; dd = S['dcod']; res = {'protocolo': 'PREREG_WF_WALKFORWARD_LIGERO.md', 'semilla_redes': SEM, 'semilla_muestreo_y_bootstrap': SEM_MUESTREO, 'replicas': B_BOOT, 'pliegues': {}}
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
for pl, (a, b) in PRUEBA.items():
    t0 = time.time(); X = X0.copy(); esc = np.load(f'{OUT}/{pl}/A_s{SEM}/escalado.npz'); TM.aplicar_escalado(X, esc['mu'], esc['sd'], TM.CLIP_Z, en_sitio=True)
    for br in BRAZOS: assert np.allclose(np.load(f'{OUT}/{pl}/{br}_s{SEM}/escalado.npz')['mu'], esc['mu']), 'escalado distinto entre brazos'
    f_te = np.flatnonzero(cand & np.isin(dd, np.arange(a, b + 1))); fte = np.sort(np.random.default_rng(SEM_MUESTREO).choice(f_te, min(100_000, len(f_te)), replace=False))
    y = S['Y'][fte]; dia = dd[fte]; pun = {}; hashes = {}
    for br in BRAZOS:
        ruta = f'{OUT}/{pl}/{br}_s{SEM}/pesos.pt'; hashes[br] = sha(ruta); red = BZ.hacer_red(br, T); red.load_state_dict(torch.load(ruta, map_location='cpu'), strict=True); pun[br] = TM.predecir(red, X, fte, T)
    del X
    auc = {br: TM.auc(y, pun[br]) for br in BRAZOS}; bt = TM.bootstrap_dias(pun, y, dia, B_BOOT, SEM_MUESTREO, ref='A')
    res['pliegues'][pl] = {'dias_prueba': [a, b], 'filas_elegibles': int(len(f_te)), 'filas_evaluadas': int(len(fte)), 'n_dias': int(len(np.unique(dia))), 'proporcion_subidas': float(y.mean()), 'auc': auc,
                           'A_menos_S': auc['A'] - auc['S'], 'A_menos_S_ic95_dias': bt['dif_S_ic'], 'A_menos_Sp': auc['A'] - auc['Sp'], 'A_menos_Sp_ic95_dias': bt['dif_Sp_ic'], 'sha256_pesos': hashes, 'seg': round(time.time() - t0)}
    log(pl, json.dumps(res['pliegues'][pl], ensure_ascii=False))
# F3 = corte de V2, redes de semilla 20261022 reutilizadas, mismas 100 000 filas de V2
z = np.load('C:/tscmp/out/modelo1_test.npz'); y3, dia3 = z['yte'], z['dia']; pun3 = {br: np.load(f'C:/tscmp/out/prueba/{br}_s{SEM}/ptest.npy') for br in BRAZOS}
auc3 = {br: TM.auc(y3, pun3[br]) for br in BRAZOS}; bt3 = TM.bootstrap_dias(pun3, y3, dia3, B_BOOT, SEM_MUESTREO, ref='A')
res['pliegues']['F3'] = {'dias_prueba': [117, 145], 'filas_evaluadas': int(len(y3)), 'n_dias': int(len(np.unique(dia3))), 'proporcion_subidas': float(y3.mean()), 'auc': auc3, 'A_menos_S': auc3['A'] - auc3['S'], 'A_menos_S_ic95_dias': bt3['dif_S_ic'],
                         'A_menos_Sp': auc3['A'] - auc3['Sp'], 'A_menos_Sp_ic95_dias': bt3['dif_Sp_ic'], 'sha256_pesos': {br: sha(f'C:/tscmp/out/prueba/{br}_s{SEM}/pesos.pt') for br in BRAZOS}, 'nota': 'redes de V2 reutilizadas'}
res['media_descriptiva_de_los_tres_pliegues'] = {'A_menos_S': float(np.mean([res['pliegues'][p]['A_menos_S'] for p in ('F1', 'F2', 'F3')])), 'A_menos_Sp': float(np.mean([res['pliegues'][p]['A_menos_Sp'] for p in ('F1', 'F2', 'F3')]))}
json.dump(res, open(f'{OUT}/WF_RESULTADO.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); log('FIN', json.dumps(res['media_descriptiva_de_los_tres_pliegues']))
