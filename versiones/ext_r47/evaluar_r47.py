"""R47: evaluacion fijada en 00_protocolo_r47.md. NO abre la prueba ni el periodo reservado (solo dias <= 2024-01-14).
Mismas 200 000 filas que R43 (indices_evaluacion_r43.npy, complemento de validacion). Modelos: A0 (originales en out/todos), A3 (out/ext_r47) y LSTM (out/todos_comparadores), cinco semillas cada uno.
Comparacion primaria UNICA: A3 - A0. Delta = media de 5 semillas de AUC(A3)-AUC(A0); bootstrap circular de bloques de 2 dias observados consecutivos (cierre circular), 10 000 replicas, semilla 20261219; IC 95 %; IC 99 % informativo (cinco contrastes).
Sensibilidad (descriptiva, siempre publicada): bloques de 1 y 4 dias, 5 000 replicas.
Uso: python -B -X utf8 evaluar_r47.py [hilos]"""
import sys, os, json, hashlib, time
sys.path[:0] = ['C:/tscmp/ext_r47', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np, torch
import tia1s_modelo as TM
import evaluar_r43 as E43
import entrenar_r43 as E
import comparadores as CP
import variantes_r47 as V
import sellar_r47 as SE
SEMS = E43.SEMS; MARGEN, B_PRINC, B_SENS, SEM_MUESTRA, SEM_BOOT, N_EVAL = 0.0005, 10_000, 5_000, 20261218, 20261219, 200_000
OUT = 'C:/tscmp/out/ext_r47'; log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)


def ruta(m, s):
    return {'A0': f'C:/tscmp/out/todos/A_s{s}', 'LSTM': f'C:/tscmp/out/todos_comparadores/LSTM_s{s}'}.get(m, f'{OUT}/{m}_s{s}')


def clasificar(d, ic, fav, des, margen=MARGEN):
    """Reglas del protocolo, sin redondeo. Semillas con delta exactamente 0 no cuentan como favorables ni desfavorables. ic = [inferior, superior] del IC95 %."""
    if d >= margen and ic[0] > 0 and fav >= 4: return 'MEJORA CONSISTENTE CON ESTIMACION >= MARGEN'
    if d > 0 and ic[0] > 0 and fav >= 4: return 'MEJORA CONSISTENTE CON ESTIMACION < MARGEN'
    if d < 0 and ic[1] < 0 and des >= 4: return 'PERJUICIO CONSISTENTE'
    return 'INCONCLUSO'


def validar_fin(m, s):
    """Valida FIN.json y pesos de una corrida A3 antes de aceptarla; devuelve la lista de problemas."""
    d = ruta(m, s); mal = []
    try: fin = json.load(open(d + '/FIN.json', encoding='utf-8'))
    except Exception as e: return [f'FIN ilegible: {e}']
    if fin.get('variante') != m or fin.get('semilla') != s: mal.append('variante/semilla distintas')
    if fin.get('parametros') != V.PARAMETROS[m]: mal.append('parametros distintos')
    if fin.get('hilos') != 14: mal.append(f"hilos {fin.get('hilos')} != 14")
    if fin.get('motivo_parada') not in ('paciencia', 'tope') or fin.get('epocas_hechas') != len(fin.get('historial', [])) or fin.get('epocas_hechas', 0) < 24: mal.append('historial o motivo de parada invalidos')
    if fin.get('dias_entrenamiento') != 204 or fin.get('dias_validacion') != 28: mal.append('dias distintos de 204/28')
    if fin.get('sha256_pesos') != hashlib.sha256(open(d + '/pesos.pt', 'rb').read()).hexdigest(): mal.append('hash de pesos no coincide con FIN')
    return mal


def finitos(o):
    if isinstance(o, dict): return all(finitos(v) for v in o.values())
    if isinstance(o, (list, tuple)): return all(finitos(v) for v in o)
    if isinstance(o, (bool, str)) or o is None: return True
    return bool(np.isfinite(o))


if __name__ == '__main__':
    hilos = int(sys.argv[1]) if len(sys.argv) > 1 else 8; torch.set_num_threads(hilos)
    if not SE.verificar(): sys.exit('SELLO ROTO: no se evalua')
    falt = lambda m: [f'{m}_s{s}' for s in SEMS if not (os.path.exists(ruta(m, s) + '/pesos.pt') and os.path.exists(ruta(m, s) + '/FIN.json'))]
    if falt('A0') or falt('LSTM'): sys.exit(f'FALTAN CONTROLES: {falt("A0") + falt("LSTM")}')
    if falt('A3'): sys.exit(f'A3 INCOMPLETA: {falt("A3")} -> ABORTADA / NO EVALUABLE (no se emite veredicto)')
    inval = {f'A3_s{s}': validar_fin('A3', s) for s in SEMS}; inval = {k: v for k, v in inval.items() if v}
    if inval: sys.exit(f'A3 INVALIDA (FIN/pesos): {inval} -> no se emite veredicto')
    e_ref = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); f_ref = np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy')
    if not all(np.array_equal(np.load(f'C:/tscmp/out/todos/A_s{q}/filas_validacion.npy'), f_ref) and np.array_equal(np.load(f'C:/tscmp/out/todos/A_s{q}/escalado.npz')['mu'], e_ref['mu']) and np.array_equal(np.load(f'C:/tscmp/out/todos/A_s{q}/escalado.npz')['sd'], e_ref['sd']) for q in SEMS):
        sys.exit('CONTROLES A: filas de parada o escalado distintos entre semillas -> no se emite veredicto')
    X, S, nom, cand, dd, tr, va = E.cargar(); esc = e_ref; TM.aplicar_escalado(X, esc['mu'], esc['sd'], TM.CLIP_Z, en_sitio=True)
    f_va = np.flatnonzero(cand & np.isin(dd, va)); fv = f_ref; comp = np.setdiff1d(f_va, fv)
    fe = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy')
    if not np.array_equal(fe, np.sort(np.random.default_rng(SEM_MUESTRA).choice(comp, N_EVAL, replace=False))) or np.intersect1d(fe, fv).size or max(nom[S['dcod'][fe]].tolist()) > '2024-01-13': sys.exit('INDICES DE EVALUACION NO COINCIDEN CON LOS SELLADOS')
    y = S['Y'][fe].astype(np.float64); dias = np.unique(dd[fe]); dpos = np.searchsorted(dias, dd[fe]); nd = len(dias); log('evaluadas', len(fe), '| dias', nd)
    if nd != 28: sys.exit(f'se esperaban 28 dias de evaluacion y hay {nd}')
    fechas = [str(x) for x in nom[dias]]; filas_por_dia = [int((dpos == k).sum()) for k in range(nd)]
    if any(len(np.unique(y[dpos == k])) < 2 for k in range(nd)): sys.exit('algun dia de evaluacion tiene una sola clase: AUC diaria indefinida; no se emite veredicto')
    pred, hashes, auc, bcs = {}, {}, {}, {}
    pesos_lect = {}
    for m in ('A0', 'LSTM', 'A3'):                                   # A3 al final: fijar16() cambia el estado global de tialif_2h; A0 y LSTM se construyen antes
        for s in SEMS:
            rp = ruta(m, s) + '/pesos.pt'; hashes[f'{m}_s{s}'] = hashlib.sha256(open(rp, 'rb').read()).hexdigest()
            red = CP.hacer_comparador('LSTM') if m == 'LSTM' else V.hacer_red(m)             # hacer_red verifica cabezas, dk, modulos y parametros
            red.load_state_dict(torch.load(rp, map_location='cpu'), strict=True)
            if m == 'A3': pesos_lect[s] = {'logits': [float(v) for v in red.w_lect.detach()], 'pesos_normalizados_indice0_posicion_actual_indice9_nueve_atras': V.pesos_lectura(red), 'mejor_epoca': json.load(open(ruta(m, s) + '/FIN.json', encoding='utf-8'))['mejor_epoca'], 'sha256_pesos': hashes[f'{m}_s{s}']}
            p = TM.predecir(red, X, fe, 32); pred[(m, s)] = p; auc[(m, s)] = TM.auc(y, p); bcs[(m, s)] = E43.bce(y, p); log(m, s, 'AUC', round(auc[(m, s)], 5))
    ens = {m: float(TM.auc(y, np.mean([pred[(m, s)] for s in SEMS], 0))) for m in ('A0', 'A3', 'LSTM')}
    preps = {(m, s): TM.preparar_auc(pred[(m, s)].astype(np.float64), y) for m in ('A0', 'A3', 'LSTM') for s in SEMS}
    pct = lambda v, q: float(np.percentile(v, q))
    res = {'protocolo': '00_protocolo_r47.md', 'filas_evaluadas': int(len(fe)), 'dias': int(nd), 'fechas_evaluacion': fechas, 'filas_por_dia': filas_por_dia, 'margen_practico': MARGEN, 'auc_por_modelo_semilla': {f'{m}_s{s}': auc[(m, s)] for (m, s) in auc},
           'bce_por_modelo_semilla': {f'{m}_s{s}': bcs[(m, s)] for (m, s) in bcs}, 'auc_ensamble_5': ens, 'sha256_pesos': hashes, 'pesos_lectura_aprendidos_por_semilla_indice0_ultima_posicion': {str(k): v for k, v in pesos_lect.items()}, 'comparaciones': {}}
    r43 = 'C:/tscmp/out/ext_r43/EVALUACION_R43.json'
    if os.path.exists(r43):
        a43 = json.load(open(r43, encoding='utf-8'))['auc_por_modelo_semilla']; res['A0_coincide_con_EVALUACION_R43'] = bool(all(abs(a43[f'A0_s{s}'] - auc[('A0', s)]) < 1e-6 for s in SEMS))
        if not res['A0_coincide_con_EVALUACION_R43']: sys.exit('AUC de A0 distintas de las de EVALUACION_R43.json (tolerancia 1e-6): se detiene el veredicto y se diagnostica')
    else: res['A0_coincide_con_EVALUACION_R43'] = 'no disponible (R43 sin evaluacion)'
    for tam, B, etiqueta in ((2, B_PRINC, 'principal_bloques_2d'), (1, B_SENS, 'sens_bloques_1d'), (4, B_SENS, 'sens_bloques_4d')):
        log('bootstrap', etiqueta, B); R = E43.boot(preps, dpos, nd, tam, B, SEM_BOOT)
        for v in ('A3', 'LSTM'):
            dr = np.mean([R[(v, s)] - R[('A0', s)] for s in SEMS], 0); d_pt = float(np.mean([auc[(v, s)] - auc[('A0', s)] for s in SEMS])); por_sem = [auc[(v, s)] - auc[('A0', s)] for s in SEMS]
            c = res['comparaciones'].setdefault(v, {}); c['delta_medio_auc'] = d_pt; c['delta_bce_medio'] = float(np.mean([bcs[(v, s)] - bcs[('A0', s)] for s in SEMS])); c['delta_por_semilla'] = por_sem
            c['semillas_favorables'] = int(sum(x > 0 for x in por_sem)); c['semillas_desfavorables'] = int(sum(x < 0 for x in por_sem)); c[etiqueta] = {'ic95': [pct(dr, 2.5), pct(dr, 97.5)]}
            if tam == 2: c[etiqueta]['ic99_informativo_cinco_contrastes'] = [pct(dr, 0.5), pct(dr, 99.5)]
    G0 = float(np.mean([auc[('LSTM', s)] - auc[('A0', s)] for s in SEMS])); res['brecha_LSTM_menos_A0'] = G0
    c = res['comparaciones']['A3']; ic = c['principal_bloques_2d']['ic95']; d = c['delta_medio_auc']; f = c['semillas_favorables']; des = c['semillas_desfavorables']
    c['delta_auc_por_dia'] = [float(np.mean([TM.auc(y[dpos == k], pred[('A3', s)][dpos == k]) - TM.auc(y[dpos == k], pred[('A0', s)][dpos == k]) for s in SEMS])) for k in range(nd)]
    if not (finitos(res) and all(np.isfinite(p).all() for p in pred.values())): sys.exit('FALLO NUMERICO: algun resultado, intervalo o prediccion no es finito; no se clasifica (fallo tecnico, no INCONCLUSO)')
    c['clasificacion'] = clasificar(d, ic, f, des); c['limite_inferior_ic95_supera_el_margen_informativo'] = bool(ic[0] > MARGEN)
    c['G0_brecha_LSTM_menos_A0'] = G0; c['G16_brecha_LSTM_menos_A3'] = G0 - d
    if G0 > 0: c['brecha_recuperada_pct'] = 100 * d / G0
    if d != 0 and c['delta_bce_medio'] != 0 and (d > 0) == (c['delta_bce_medio'] > 0): c['aviso'] = 'Conflicto entre AUC y BCE: una metrica mejora y la otra empeora (ambas diferencias distintas de cero): informar'
    c['dispersion_entre_semillas_delta'] = float(np.std(c['delta_por_semilla'], ddof=1))
    res['secundarios_descriptivos_sin_influencia_en_la_clasificacion'] = ['auc_ensamble_5', 'comparaciones.LSTM', 'delta_auc_por_dia', 'sens_bloques_1d', 'sens_bloques_4d', 'ic99_informativo_cinco_contrastes', 'limite_inferior_ic95_supera_el_margen_informativo']
    json.dump(res, open(f'{OUT}/EVALUACION_R47.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: res[k] for k in ('auc_ensamble_5', 'brecha_LSTM_menos_A0')}, indent=1)); print(json.dumps({k: c[k] for k in ('delta_medio_auc', 'semillas_favorables', 'clasificacion')}, indent=1))
    log('EVALUACION_FIN sha256 EVALUACION_R47.json =', SE.sha(f'{OUT}/EVALUACION_R47.json'))
