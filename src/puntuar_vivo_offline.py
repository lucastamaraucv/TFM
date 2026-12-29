"""Puntuacion OFFLINE de los rasgos grabados en vivo (btc_cloud.vivo_fut_rasgos_1s) con las redes CONGELADAS de la tesis (A = TIA-LIF-MS, S = TS-LIF base, Sp = control de capacidad).
Evaluacion retrospectiva descriptiva sobre datos propios; NO es un contraste registrado ni sustituye a V2/V3/V5. No entrena nada, no escribe en la base de datos.
Reglas identicas al historico: preparar_datos (T=32 s contiguos del mismo dia, etiqueta = signo de d1 con d1 != 0), escalado ajustado SOLO con el entrenamiento de V2 y recorte a +-10.
Uso: python puntuar_vivo_offline.py [hilos] [semilla]   (por defecto 3 hilos y semilla 20261022)"""
import sys, os, json, time, subprocess, hashlib, io
sys.path.insert(0, 'C:/tscmp/src'); sys.path.insert(0, 'C:/tscmp/codigo/cloud'); sys.path.insert(0, 'C:/tscmp/codigo/web_monitor')
import numpy as np, torch, pandas as pd
from sklearn.metrics import roc_auc_score
import brazos as BZ
import tia1s_modelo as TM
HILOS = int(sys.argv[1]) if len(sys.argv) > 1 else 3; SEM = int(sys.argv[2]) if len(sys.argv) > 2 else 20261022
torch.set_num_threads(HILOS); log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
OUT = 'C:/tscmp/out/vivo_offline'; os.makedirs(OUT, exist_ok=True); T = 32; BRAZOS = ('A', 'S', 'Sp')
# ---- 1 escalado de V2 (solo entrenamiento) y comprobacion contra el del modelo 1 de la web
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8')); P = {**TM.DEFECTO, **cfg['parametros']}
dias_fn, cargar_fn = TM.fuente_datos('npz'); D = cargar_fn(TM.elegir_dias(dias_fn(), P['dias'])); Xh = np.ascontiguousarray(D['X'], dtype=np.float32); Sh = TM.preparar_datos(D, T); del D
tr_d, va_d, te_d, emb = TM.dividir_dias(len(Sh['nombres']), Sh['t_dia']); f_tr = np.flatnonzero(Sh['ok'] & Sh['lab'] & np.isin(Sh['dcod'], tr_d))
mu, sd = TM.ajustar_escalado(Xh, f_tr, np.random.default_rng(int(P['semilla']))); del Xh, Sh
esc_web = json.load(open('C:/datos_tslif/tia1s/modelo_1/escalado.json', encoding='utf-8')); mu_w, sd_w = np.asarray(esc_web['mu'], np.float32), np.asarray(esc_web['sd'], np.float32)
dif_esc = float(max(np.abs(mu - mu_w).max(), np.abs(sd - sd_w).max())); log('escalado V2 vs escalado de la web: dif max', dif_esc)
# ---- 2 rasgos grabados en vivo
cols = list(TM.RASGOS); q = f"select t_ms, dia, mid, {', '.join(cols)}, d1, valido1 from btc_cloud.vivo_fut_rasgos_1s order by t_ms"
env = {**os.environ, 'PGPASSWORD': os.environ['PGPASSWORD']}
csv = subprocess.run(['C:/Program Files/PostgreSQL/18/bin/psql', '-h', '127.0.0.1', '-U', 'root', '-d', 'btc_cloud', '-A', '-F', ',', '--csv', '-c', q], capture_output=True, text=True, env=env, encoding='utf-8').stdout
df = pd.read_csv(io.StringIO(csv)); n0 = len(df); df = df.drop_duplicates('t_ms').reset_index(drop=True); log('filas leidas', n0, '| sin repetidos', len(df))
sha_datos = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()
X = np.ascontiguousarray(df[cols].to_numpy(np.float32)); Dv = {'X': X, 't_ms': df['t_ms'].to_numpy(np.int64), 'dia': df['dia'].astype(str).to_numpy(), 'd1': df['d1'].to_numpy(np.float32), 'valido1': df['valido1'].astype(bool).to_numpy()}
S = TM.preparar_datos(Dv, T); TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)
fil = np.flatnonzero(S['ok'] & S['lab']); y = S['Y'][fil]; dia_f = np.asarray(S['nombres'])[S['dcod'][fil]]; t_f = S['t'][fil]
log('filas con ventana valida y etiqueta:', len(fil), '| dias:', len(np.unique(dia_f)), '| proporcion subidas', float(y.mean()))
# ---- 3 puntuacion con las redes congeladas (hash comprobado)
cong = {}
for l in open('C:/tscmp/out/PESOS_CONGELADOS_SHA256.txt', encoding='utf-8'):
    h, ruta = l.split(None, 1); cong[os.path.basename(os.path.dirname(ruta.strip().replace('\\', '/')))] = h
P_ = {}
for b in BRAZOS:
    k = f'{b}_s{SEM}'; ruta = f'C:/tscmp/out/prueba/{k}/pesos.pt'; h = hashlib.sha256(open(ruta, 'rb').read()).hexdigest(); assert h == cong[k], f'hash distinto: {k}'
    red = BZ.hacer_red(b, T); red.load_state_dict(torch.load(ruta, map_location='cpu'), strict=True); t0 = time.time(); P_[b] = TM.predecir(red, X, fil, T); log(b, 'puntuado', len(fil), 'filas en', round(time.time() - t0), 's | AUC', float(roc_auc_score(y, P_[b])))
obi = np.asarray(df['obi'], np.float64)[fil]
np.savez_compressed(f'{OUT}/predicciones_s{SEM}.npz', t_ms=t_f, dia=dia_f, y=y, A=P_['A'], S=P_['S'], Sp=P_['Sp'], obi=obi)
# ---- 4 resumen descriptivo: todo y por periodo (antes / despues de congelar los pesos)
corte_ms = int(max(os.path.getmtime(f'C:/tscmp/out/prueba/{b}_s{s}/pesos.pt') for b in BRAZOS for s in (20261022, 20262022, 20263022, 20264022, 20265022)) * 1000)
def resumen(m, nombre):
    if m.sum() < 2000 or len(np.unique(y[m])) < 2: return {'nombre': nombre, 'filas': int(m.sum()), 'nota': 'muy pocas filas para un AUC fiable'}
    a = {b: float(roc_auc_score(y[m], P_[b][m])) for b in BRAZOS}; a['OBI'] = float(roc_auc_score(y[m], obi[m]))
    return {'nombre': nombre, 'filas': int(m.sum()), 'dias': int(len(np.unique(dia_f[m]))), 'proporcion_subidas': float(y[m].mean()), 'auc': a, 'A_menos_S': a['A'] - a['S'], 'A_menos_Sp': a['A'] - a['Sp'], 'A_menos_OBI': a['A'] - a['OBI']}
res = {'semilla': SEM, 'hilos': HILOS, 'escalado_dif_max_vs_web': dif_esc, 'sha256_rasgos_leidos': sha_datos, 'filas_leidas': n0, 'filas_sin_repetidos': int(len(df)), 'corte_pesos_congelados_ms': corte_ms,
       'hashes_pesos_ok': True, 'todo': resumen(np.ones(len(y), bool), 'todo lo grabado'), 'antes_de_congelar_pesos': resumen(t_f < corte_ms, 'antes de congelar los pesos'), 'despues_de_congelar_pesos': resumen(t_f >= corte_ms, 'despues de congelar los pesos'),
       'por_dia': [resumen(dia_f == d, str(d)) for d in sorted(np.unique(dia_f))],
       'nota': 'evaluacion retrospectiva descriptiva sobre rasgos grabados en vivo; no es un contraste registrado; el IC por dias requiere mas dias'}
json.dump(res, open(f'{OUT}/resumen_s{SEM}.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
for k in ('todo', 'antes_de_congelar_pesos', 'despues_de_congelar_pesos'): log(k, json.dumps(res[k], ensure_ascii=False))
