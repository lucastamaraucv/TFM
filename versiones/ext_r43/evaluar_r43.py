"""R43: evaluacion fijada en 00_protocolo_r43.md. NO abre la prueba ni el periodo reservado (solo dias <= 2024-01-14).
Conjunto de evaluacion: filas elegibles de los 28 dias de validacion MENOS las 8 192 filas de parada de A original; muestra de 200 000 con semilla 20261218 (sin reemplazo, ordenada).
Modelos: A0 (originales en out/todos), A1, A2, A7 (out/ext_r43) y LSTM (out/todos_comparadores), cinco semillas cada uno.
Estadistica: diferencia pareada por semilla de AUC (variante - A0), media de las 5; bootstrap circular de bloques de 2 dias consecutivos (14 bloques de 28 dias), 10 000 replicas, semilla 20261219, IC 95 % y 98,33 % (Bonferroni para 3 variantes);
sensibilidad con bloques de 1 y de 4 dias (5 000 replicas). Uso: python -B -X utf8 evaluar_r43.py [hilos]"""
import sys, os, json, hashlib, time
sys.path[:0] = ['C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np, torch
import tia1s_modelo as TM
import variantes_r43 as V
import entrenar_r43 as E
import comparadores as CP
import sellar_r43 as SE
SEMS = [20261022, 20262022, 20263022, 20264022, 20265022]; MODELOS = ('A0', 'A1', 'A2', 'A7', 'LSTM'); VARS = ('A1', 'A2', 'A7')
SEM_MUESTRA, SEM_BOOT, N_EVAL, B_PRINC, B_SENS, MARGEN = 20261218, 20261219, 200_000, 10_000, 5_000, 0.0005
OUT = 'C:/tscmp/out/ext_r43'; log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)


def ruta(m, s):
    return {'A0': f'C:/tscmp/out/todos/A_s{s}', 'LSTM': f'C:/tscmp/out/todos_comparadores/LSTM_s{s}'}.get(m, f'{OUT}/{m}_s{s}')


def construir(m):
    return CP.hacer_comparador('LSTM') if m == 'LSTM' else V.hacer_red(m)


def bce(y, p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def boot(preps, dpos, nd, tam, B, semilla, bce_unused=None):
    """Bloques circulares de `tam` dias; devuelve, por replica, el AUC de cada (modelo, semilla)."""
    rng = np.random.default_rng(semilla); nb = nd // tam if nd % tam == 0 else int(np.ceil(nd / tam)); R = {k: np.empty(B) for k in preps}
    cobertura = np.stack([(np.arange(nd) - s) % nd < tam for s in range(nd)]).astype(np.int64)        # [inicio, dia]
    for b in range(B):
        w_dia = cobertura[rng.integers(0, nd, nb)].sum(0); w = w_dia[dpos]
        for k, pr in preps.items(): R[k][b] = TM.auc_w(pr, w)
    return R


if __name__ == '__main__':
    hilos = int(sys.argv[1]) if len(sys.argv) > 1 else 8; torch.set_num_threads(hilos)
    if not SE.verificar(): sys.exit('SELLO ROTO: no se evalua')
    falt = lambda m: [f'{m}_s{s}' for s in SEMS if not (os.path.exists(ruta(m, s) + '/pesos.pt') and os.path.exists(ruta(m, s) + '/FIN.json'))]
    if falt('A0') or falt('LSTM'): sys.exit(f'FALTAN CONTROLES: {falt("A0") + falt("LSTM")}')
    COMPLETAS = [v for v in VARS if not falt(v)]; ABORTADAS = {v: falt(v) for v in VARS if falt(v)}; MODELOS = ('A0',) + tuple(COMPLETAS) + ('LSTM',); log('variantes completas', COMPLETAS, '| no evaluables', ABORTADAS)
    X, S, nom, cand, dd, tr, va = E.cargar(); esc = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, esc['mu'], esc['sd'], TM.CLIP_Z, en_sitio=True)
    f_va = np.flatnonzero(cand & np.isin(dd, va)); fv = np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy'); comp = np.setdiff1d(f_va, fv)
    fe = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); assert np.array_equal(fe, np.sort(np.random.default_rng(SEM_MUESTRA).choice(comp, N_EVAL, replace=False))); assert np.intersect1d(fe, fv).size == 0 and max(nom[S['dcod'][fe]].tolist()) <= '2024-01-13'
    y = S['Y'][fe].astype(np.float64); dias = np.unique(dd[fe]); dpos = np.searchsorted(dias, dd[fe]); nd = len(dias); log('filas elegibles val', len(f_va), '| complemento', len(comp), '| evaluadas', len(fe), '| dias', nd)
    pred, hashes, auc, bcs = {}, {}, {}, {}
    for m in MODELOS:
        for s in SEMS:
            rp = ruta(m, s) + '/pesos.pt'; hashes[f'{m}_s{s}'] = hashlib.sha256(open(rp, 'rb').read()).hexdigest(); red = construir(m); red.load_state_dict(torch.load(rp, map_location='cpu'), strict=True)
            p = TM.predecir(red, X, fe, 32); pred[(m, s)] = p; auc[(m, s)] = TM.auc(y, p); bcs[(m, s)] = bce(y, p); log(m, s, 'AUC', round(auc[(m, s)], 5))
    ens = {m: float(TM.auc(y, np.mean([pred[(m, s)] for s in SEMS], 0))) for m in MODELOS}
    preps = {(m, s): TM.preparar_auc(pred[(m, s)].astype(np.float64), y) for m in MODELOS for s in SEMS}
    pct = lambda v, q: float(np.percentile(v, q)); res = {'protocolo': '00_protocolo_r43.md', 'filas_evaluadas': int(len(fe)), 'dias': int(nd), 'margen_practico': MARGEN, 'auc_por_modelo_semilla': {f'{m}_s{s}': auc[(m, s)] for (m, s) in auc},
                                                         'bce_por_modelo_semilla': {f'{m}_s{s}': bcs[(m, s)] for (m, s) in bcs}, 'auc_ensamble_5': ens, 'sha256_pesos': hashes, 'comparaciones': {}}
    for tam, B, etiqueta in ((2, B_PRINC, 'principal_bloques_2d'), (1, B_SENS, 'sens_bloques_1d'), (4, B_SENS, 'sens_bloques_4d')):
        log('bootstrap', etiqueta, B); R = boot(preps, dpos, nd, tam, B, SEM_BOOT)
        for v in tuple(COMPLETAS) + ('LSTM',):
            dr = np.mean([R[(v, s)] - R[('A0', s)] for s in SEMS], 0); d_pt = float(np.mean([auc[(v, s)] - auc[('A0', s)] for s in SEMS]))
            por_sem = [auc[(v, s)] - auc[('A0', s)] for s in SEMS]
            c = res['comparaciones'].setdefault(v, {}); c['delta_medio_auc'] = d_pt; c['delta_bce_medio'] = float(np.mean([bcs[(v, s)] - bcs[('A0', s)] for s in SEMS])); c['delta_por_semilla'] = por_sem
            c['semillas_favorables'] = int(sum(x > 0 for x in por_sem)); c['semillas_desfavorables'] = int(sum(x < 0 for x in por_sem))
            c[etiqueta] = {'ic95': [pct(dr, 2.5), pct(dr, 97.5)], 'ic98_33': [pct(dr, 0.8333), pct(dr, 99.1667)]}
    G0 = float(np.mean([auc[('LSTM', s)] - auc[('A0', s)] for s in SEMS])); res['brecha_LSTM_menos_A0'] = G0
    if not (all(np.isfinite(list(auc.values()))) and all(np.isfinite(list(bcs.values()))) and np.isfinite(G0) and all(np.isfinite(res['comparaciones'][v]['principal_bloques_2d']['ic98_33']).all() and np.isfinite(res['comparaciones'][v]['delta_medio_auc']) for v in tuple(COMPLETAS) + ('LSTM',))):
        sys.exit('FALLO NUMERICO: AUC, BCE o intervalos no finitos; no se clasifica (fallo tecnico, no INCONCLUSO)')
    for v in COMPLETAS:
        c = res['comparaciones'][v]; ic = c['principal_bloques_2d']['ic98_33']; d = c['delta_medio_auc']; f = c['semillas_favorables']; des = c['semillas_desfavorables']
        if d >= MARGEN and ic[0] > 0 and f >= 4: cl = 'MEJORA RELEVANTE Y CONSISTENTE'
        elif d > 0 and ic[0] > 0 and f >= 4: cl = 'MEJORA PEQUENA'
        elif d < 0 and ic[1] < 0 and des >= 4: cl = 'PERJUICIO CONSISTENTE'
        else: cl = 'INCONCLUSO'
        c['clasificacion'] = cl
        c['G0_brecha_LSTM_menos_A0'] = G0; c['GV_brecha_LSTM_menos_V'] = G0 - d
        if G0 > 0: c['brecha_recuperada_pct'] = 100 * d / G0
        if d * c['delta_bce_medio'] > 0: c['aviso'] = 'Conflicto entre AUC y BCE (AUC y BCE no mejoran a la vez): informar'
        c['dispersion_entre_semillas_delta'] = float(np.std(c['delta_por_semilla'], ddof=1))
        c['delta_auc_por_dia'] = [float(np.mean([TM.auc(y[dpos == k], pred[(v, s)][dpos == k]) - TM.auc(y[dpos == k], pred[('A0', s)][dpos == k]) for s in SEMS])) for k in range(nd)]
    res['variantes_no_evaluables'] = {v: 'ABORTADA / NO EVALUABLE (faltan: ' + ', '.join(f) + ')' for v, f in ABORTADAS.items()}
    res['secundarios_descriptivos_sin_influencia_en_la_clasificacion'] = ['auc_ensamble_5', 'comparaciones.LSTM', 'delta_auc_por_dia', 'sens_bloques_1d', 'sens_bloques_4d']
    json.dump(res, open(f'{OUT}/EVALUACION_R43.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ('auc_ensamble_5', 'brecha_LSTM_menos_A0')}, indent=1)); print(json.dumps({v: {k: res['comparaciones'][v][k] for k in ('delta_medio_auc', 'semillas_favorables', 'clasificacion')} for v in COMPLETAS}, indent=1))
    log('EVALUACION_FIN sha256 EVALUACION_R43.json =', SE.sha(f'{OUT}/EVALUACION_R43.json'))
