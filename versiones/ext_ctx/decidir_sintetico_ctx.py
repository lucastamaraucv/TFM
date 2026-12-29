"""Aplica el criterio sellado del sintetico (seccion 4 del protocolo). Uso: python -X utf8 decidir_sintetico_ctx.py"""
import json, sys, hashlib, numpy as np
sys.path[:0] = ['C:/tscmp/ext_ctx']
import sellar_ctx as SE
BRAZOS = ('CTX', 'CTX-R', 'CTX-F', 'CTX-M', 'CTX-C', 'LSTM', 'GRU', 'A1', 'S', 'Sp')
D, SEM = 'C:/tscmp/out/ext_ctx_sintetico', (88101, 88102, 88103); M = lambda b, s: json.load(open(f'{D}/{b}_s{s}.json'))['metricas']


def cumple(m):
    c = m['corr_lambda']
    return {'auc>=0,850': m['auc'] >= .85, 'P>=0,870': m['auc_P'] >= .87, 'H>=0,850': m['auc_H'] >= .85, 'N en 0,48-0,52': .48 <= m['auc_N'] <= .52, 'localiza por aporte>=70%': m['pos_aporte'] >= .70, 'corr perilla>=0,50': c is not None and c >= .5,
            'lambda H-P>=0,20': m['lambda_H'] - m['lambda_P'] >= .2, 'signo>=90%': m['signo_recuperado'] >= .9, 'desv N<=0,10': m['desv_N'] <= .1}


def validar():
    """Los 30 resultados completos, con su brazo y semilla, metricas finitas y producidos por el codigo sellado."""
    if not SE.verificar(): sys.exit('SELLO ROTO')
    h = {f: SE.sha('C:/tscmp/ext_ctx/' + f) for f in ('red_ctx.py', 'generador_ctx.py', 'sintetico_ctx.py')}
    for b in BRAZOS:
        for s in SEM:
            r = json.load(open(f'{D}/{b}_s{s}.json')); v = [x for k, x in r['metricas'].items() if not (k == 'corr_lambda' and x is None)]
            assert r['brazo'] == b and r['semilla'] == s and r['sha_codigo'] == h and len(r['historial']) == 20, (b, s); assert np.isfinite(np.hstack([np.ravel(x) for x in v]).astype(float)).all(), (b, s, 'no finito')


if __name__ == '__main__':
    validar()
    K = {s: cumple(M('CTX', s)) for s in SEM}; dif = lambda b: float(np.mean([M('CTX', s)['auc'] - M(b, s)['auc'] for s in SEM])); n = sum(all(k.values()) for k in K.values())
    r = {'auc_media_por_brazo': {b: float(np.mean([M(b, s)['auc'] for s in SEM])) for b in BRAZOS}, 'criterios': K, 'semillas_que_cumplen_todo': n, 'CTX-CTX-R (>=0,05)': dif('CTX-R'), 'CTX-CTX-F (>=0,002, no decide el avance)': dif('CTX-F')}; r['AVANZA_A_BTC'] = bool(n >= 2 and r['CTX-CTX-R (>=0,05)'] >= .05)
    json.dump(r, open(D + '/DECISION.json', 'w'), indent=1); print(json.dumps(r, indent=1, ensure_ascii=False))
