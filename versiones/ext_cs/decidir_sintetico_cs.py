"""Aplica UNA vez el criterio sellado del sintetico (protocolo, seccion 4). Uso: python -B -X utf8 decidir_sintetico_cs.py"""
import sys, os, json; sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, comun_cs as K_, sellar_cs as SE, sintetico_cs as T, decidir_sintetico_ctx as DC, red_cs as N
D, SEM = T.OUT, (100101, 100102, 100103)


def cumple(m, x):
    """Los nueve criterios de TS-LIF-CTX, con localizacion estricta, y AUC de z0 en el regimen P."""
    return DC.cumple(m | {'pos_aporte': x['pos_aporte_estricto']}) | {'P(z0)>=0,870': x['auc_P_z0'] >= .87}


def veredicto():
    """Se calcula siempre desde los seis resultados validados."""
    M = {}; cod = {f: T.sha(f) for f in T.COD}
    for b in ('CS', 'CS-R'):
        for s in SEM: K_.validar_sintetico(b, s); M[b, s] = K_.leer(f'{D}/{b}_s{s}.json'); assert M[b, s]['sha_codigo'] == cod, (b, s)
    K = {str(s): cumple(M['CS', s]['metricas'], M['CS', s]['extra']) for s in SEM}; n = sum(all(k.values()) for k in K.values()); med = lambda b, g, k: float(np.mean([M[b, s][g][k] for s in SEM])); dif = med('CS', 'metricas', 'auc') - med('CS-R', 'metricas', 'auc')
    return {'auc': {f'{b}_s{s}': M[b, s]['metricas']['auc'] for b, s in M}, 'medias_CS': {k: med('CS', 'metricas', k) for k in ('auc', 'auc_P', 'auc_H', 'auc_N', 'auc_z0', 'pos_aporte', 'pos_atencion_media', 'lambda_P', 'lambda_H', 'lambda_N', 'signo_recuperado', 'desv_N')} | {k: med('CS', 'extra', k) for k in ('auc_P_z0', 'pos_aporte_estricto', 'auc_H_pesos_uniformes', 'mudas_P1', 'mudas_P2')},
            'corr_lambda': {str(s): M['CS', s]['metricas']['corr_lambda'] for s in SEM}, 'criterios': K, 'semillas_que_cumplen_todo': n, 'CS-CS-R (>=0,05)': dif, 'AVANZA_A_BTC': bool(n >= 2 and dif >= .05)}


if __name__ == '__main__':
    assert not os.path.exists(D + '/DECISION.json'), 'ya decidido'
    if not SE.verificar(): sys.exit(4)
    r = {'manifiesto': K_.manifiesto(), 'entradas': K_.entradas('sintetico')} | veredicto(); K_.guardar(D + '/DECISION.json', r); print(json.dumps(r, indent=1, ensure_ascii=False))
