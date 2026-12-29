"""Prueba de causalidad desde los EVENTOS BRUTOS hasta los rasgos de 1 s (auditoria de fuga, tarea A del plan priorizado).
Para un dia y un corte c (ms): (1) TRUNCAR: se eliminan del libro y de los trades todos los eventos con tiempo >= c; (2) ENVENENAR: se sustituyen los eventos con tiempo >= c por
valores aleatorios. En ambos casos las filas g con T = t0 + 1000 g <= c de X, medio, bid, ask, edad y T deben ser IDENTICAS bit a bit a las del dia completo.
Si alguna fila cambia, hay informacion futura en el rasgo. Uso: python prueba_truncamiento.py DIA CORTE_S [CORTE_S ...]   (CORTE_S = segundo del dia, puede ser fraccional)"""
import sys, os, json, time
sys.path.insert(0, 'C:/tscmp/v5/code/cloud'); sys.path.insert(0, 'C:/tscmp/v5/code/web_monitor')
import recursos
import numpy as np, pandas as pd
import libro_artefactos as LA
import seg_fase0 as S

NS = S.NS
def libro_con(rl, corte, modo, rng):
    for c in LA.leer_libro(rl):
        post = c['t'] >= corte
        if modo == 'truncar':
            if post.all(): return
            yield {k: v[~post] for k, v in c.items()} if post.any() else c
            if post.any(): return
        else:
            if post.any():
                c = {k: v.copy() for k, v in c.items()}; n = int(post.sum())
                c['bp'][post] = 20000 + rng.random(n) * 5; c['ap'][post] = c['bp'][post] + 0.1; c['bq'][post] = rng.random(n) * 50 + .1; c['aq'][post] = rng.random(n) * 50 + .1
            yield c

def comparar(a, b):
    return bool(np.array_equal(a, b, equal_nan=(a.dtype.kind == 'f')))

def probar(dd, cortes_s):
    nl, nt, rl, rt = S.rutas_dia(dd); t0 = int(pd.Timestamp(dd, tz='UTC').value // 10 ** 6)
    tt, sq, ctl = S.leer_trades(rt, t0); ref = np.load(f'C:/datos_tslif/seg_fase0/{dd}.npz') if os.path.exists(f'C:/datos_tslif/seg_fase0/{dd}.npz') else np.load(f'C:/datos_tslif/seg_impares/{dd}.npz')
    res = []
    for cs in cortes_s:
        corte = t0 + int(round(cs * 1000)); gmax = (corte - t0) // 1000
        for modo in ('truncar', 'envenenar'):
            rng = np.random.default_rng(7); m = tt < corte
            if modo == 'truncar': tt2, sq2 = tt[m], sq[m]
            else:
                tt2, sq2 = tt.copy(), sq.copy(); sq2[~m] = rng.normal(0, 5, int((~m).sum()))
            t1 = time.time(); X, mid, ex = S.malla_ext(libro_con(rl, corte, modo, rng), tt2, sq2, t0)
            filas = slice(0, gmax + 1)
            ok = {'X': comparar(X[filas].astype(np.float32), ref['X'][filas]), 'mid': comparar(mid[filas], ref['mid'][filas]), 'bid': comparar(ex['bid'][filas], ref['bid'][filas]),
                  'ask': comparar(ex['ask'][filas], ref['ask'][filas]), 'edad': comparar(ex['edad'][filas], ref['edad'][filas]), 'T': comparar(ex['T'][filas], ref['T'][filas])}
            cambian_despues = int((~np.isclose(X[gmax + 1:], ref['X'][gmax + 1:].astype(np.float64), equal_nan=True)).any(1).sum())
            res.append({'dia': dd, 'corte_s': cs, 'modo': modo, 'filas_comparadas': int(gmax + 1), 'identicas': ok, 'todo_identico': all(ok.values()), 'filas_posteriores_que_cambian(esperado>0 en truncar)': cambian_despues, 'segundos': round(time.time() - t1, 1)})
            print(dd, cs, modo, 'filas', gmax + 1, 'IDENTICO' if all(ok.values()) else 'DIFERENTE ' + str(ok), '| filas posteriores que cambian:', cambian_despues, f'({time.time()-t1:.0f}s)', flush=True)
    return res

if __name__ == '__main__':
    recursos.limitar(); dd = sys.argv[1]; r = probar(dd, [float(x) for x in sys.argv[2:]])
    os.makedirs('C:/tscmp/out/truncamiento', exist_ok=True); json.dump(r, open(f'C:/tscmp/out/truncamiento/{dd}.json', 'w', encoding='utf-8'), indent=1)
    print('TRUNCAMIENTO_OK' if all(x['todo_identico'] for x in r) else 'TRUNCAMIENTO_FALLA', flush=True)
