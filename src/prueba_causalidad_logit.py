"""Prueba de causalidad DENTRO de la red, hasta el logit (anexo tecnico para el tutor, aviso 1).
Con pesos congelados (pesos.pt de cada brazo y semilla de V2) se toman ventanas de T filas de dias de ENTRENAMIENTO (no se usa ni la validacion ni la prueba),
se envenenan las filas posteriores a la posicion p (valores aleatorios) y se comprueba que los logits de las posiciones <= p son IDENTICOS bit a bit.
Control positivo: los logits de las posiciones > p deben cambiar. No calcula ninguna metrica de acierto ni AUC.
Uso: python prueba_causalidad_logit.py [N_VENTANAS] [HILOS]"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/src')
import numpy as np
import torch
import brazos as BZ
import tia1s_modelo as TM

N = int(sys.argv[1]) if len(sys.argv) > 1 else 256
HILOS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
torch.set_num_threads(HILOS)
log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
cfg = json.load(open('C:/datos_tslif/tia1s/modelo_1/config.json', encoding='utf-8'))
P = {**TM.DEFECTO, **cfg['parametros']}; T = int(P['T'])
SEEDS = [20261022, 20262022, 20263022, 20264022, 20265022]
CORTES = [7, 15, 23, 30]

dias_fn, cargar_fn = TM.fuente_datos('npz')
todos = TM.elegir_dias(dias_fn(), P['dias'])
sel = todos[:3]                                            # los 3 dias MAS ANTIGUOS (entrenamiento)
D = cargar_fn(sel)
X = np.ascontiguousarray(D['X'], dtype=np.float32)
S = TM.preparar_datos(D, T)
cand = np.flatnonzero(S['ok'] & S['lab'])
mu, sd = TM.ajustar_escalado(X, cand, np.random.default_rng(0))
TM.aplicar_escalado(X, mu, sd, TM.CLIP_Z, en_sitio=True)    # escalado ajustado SOLO con estos dias de entrenamiento (propiedad de causalidad: el valor exacto no importa)
rng = np.random.default_rng(12345)
fin = np.sort(rng.choice(cand, min(N, len(cand)), replace=False))
W_real = TM.ventanas(X, fin, T)                             # [B, T, C]
W_alea = torch.from_numpy(rng.standard_normal(W_real.shape).astype(np.float32))
log('dias usados', [str(d)[:10] for d in sel], '| ventanas', len(fin), '| T', T, '| C', W_real.shape[2])

def logits(red, W):
    red.eval()
    with torch.inference_mode():
        lg = red.todo(W)[0].clone()                         # logits por posicion [B, T]
        assert torch.equal(lg[:, -1], red(W)), 'el logit de la ultima posicion debe coincidir con la salida de la red'
        return lg

res, todo_ok = [], True
for brazo in ('A', 'S', 'Sp'):
    for s in SEEDS:
        ruta = f'C:/tscmp/out/prueba/{brazo}_s{s}/pesos.pt'
        if not os.path.exists(ruta):
            log('FALTA', ruta); continue
        red = BZ.hacer_red(brazo, T); red.load_state_dict(torch.load(ruta, map_location='cpu')); red.eval()
        for nombre, W in (('ventanas_reales', W_real), ('ventanas_aleatorias', W_alea)):
            base = logits(red, W)
            for p in CORTES:
                W2 = W.clone(); W2[:, p + 1:, :] = torch.from_numpy(rng.standard_normal(W[:, p + 1:, :].shape).astype(np.float32)) * 5.0
                alt = logits(red, W2)
                dif_pasado = float((base[:, :p + 1] - alt[:, :p + 1]).abs().max())
                dif_futuro = float((base[:, p + 1:] - alt[:, p + 1:]).abs().max())
                ok = bool(torch.equal(base[:, :p + 1], alt[:, :p + 1])) and dif_futuro > 0
                todo_ok &= ok
                res.append({'brazo': brazo, 'semilla': s, 'entrada': nombre, 'corte_posicion': p, 'dif_max_posiciones_hasta_p': dif_pasado,
                            'dif_max_posiciones_posteriores': dif_futuro, 'identico_hasta_p': dif_pasado == 0.0, 'control_positivo_cambia_despues': dif_futuro > 0, 'ok': ok})
        r0 = [x for x in res if x['brazo'] == brazo and x['semilla'] == s]
        log(brazo, s, 'OK' if all(x['ok'] for x in r0) else 'FALLA', '| max dif hasta p:', max(x['dif_max_posiciones_hasta_p'] for x in r0))
out = {'prueba': 'causalidad hasta el logit con pesos congelados', 'dias_usados': [str(d)[:10] for d in sel], 'ventanas': int(len(fin)), 'T': T, 'cortes': CORTES,
       'envenenado': 'filas posteriores a p sustituidas por N(0,1)*5', 'resultados': res, 'todo_ok': bool(todo_ok), 'n_casos': len(res)}
os.makedirs('C:/tscmp/out/causalidad_logit', exist_ok=True)
json.dump(out, open('C:/tscmp/out/causalidad_logit/resultado.json', 'w', encoding='utf-8'), indent=1)
log('CAUSALIDAD_LOGIT_OK' if todo_ok else 'CAUSALIDAD_LOGIT_FALLA', '| casos', len(res))
