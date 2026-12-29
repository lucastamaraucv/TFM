"""R77: evaluacion fijada en 00_protocolo_r77.md. Una sola apertura de la reserva conservadora (indices_reserva_r77.npy, sellada antes de entrenar). Solo archivos <= 2024-01-13.
Cinco contrastes primarios (Bonferroni, IC 99 %; bootstrap circular pareado de bloques de 2 dias observados, 10 000 replicas, semilla 20261231), medias de diferencias por semilla:
  C1  G = AUC(AS) − AUC(A1R)                     MEJORA >= MARGEN si G >= +0,0005, limite inferior > 0 y >= 4/5 favorables (categorias como R46/R64)
  C2  AUC(AS) − AUC(AT)                          favorable si limite inferior > 0 y >= 4/5 favorables
  C3  AUC(AS) − AUC(SpS)                         idem
  C4  G − [AUC(SpS) − AUC(Sp1)]                  idem (Sp1 = las 5 redes de R54, validadas)
  C5  G_N = AUC(AN) − AUC(A1R)                   entrada no lineal (anadida por el autor el 20/12): mismas categorias que C1; SIN atribucion a la atencion (no hay control SpN)
Conclusion: «MEJORA ATRIBUIBLE A LA ATENCION» solo si C1 = MEJORA >= MARGEN y C2, C3 y C4 favorables; «MEJORA ARQUITECTONICA SIN ATRIBUCION» si C1 es CUALQUIERA de las dos (incluida < margen con C2-C4 favorables)
categorias de mejora y falta alguno de los otros; en otro caso, la categoria de C1. Descriptivos sin decision: IC 95 % de cada contraste, sensibilidad con bloques de 1 y
4 dias (5 000 replicas), A1R − A1 de R43 (efecto de 7 frente a 14 hilos), AS − A0, LSTM/GRU/GBM6 − AS (igualar = solo descriptivo), BCE y ensambles.
Uso: python -B -X utf8 evaluar_r77.py [hilos] | python evaluar_r77.py validar"""
import sys, os, json, hashlib, time
sys.path[:0] = ['C:/tscmp/ext_r77_pg1', 'C:/tscmp/ext_r64_ar', 'C:/tscmp/ext_r53_r54', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np, torch
import tia1s_modelo as TM
import evaluar_r43 as E43
import entrenar_r43 as E
import comparadores as CP
import variantes_r77 as V
import variantes_r43 as V43
import preparar_r77 as PR
import sellar_r77 as SE
SEMS = E43.SEMS; MARGEN, B_PRINC, B_SENS, SEM_BOOT, T_MAX_MS = 0.0005, 10_000, 5_000, 20261231, 1_705_190_400_000
Q = 0.5                                                                                                # IC 99 % (5 contrastes) -> percentiles 0,5 y 99,5
Q_PROGRAMA = 2.5 / 14                                                                                 # sensibilidad del programa: 14 contrastes primarios (R43 3, R46 1, R47 1, R53/R54 3, R64 1, R77 5) -> IC 99,642857 %
OUT = 'C:/tscmp/out/ext_r77_pg1'; log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
RUTAS = {'A1R': OUT + '/A1R_s{}', 'AS': OUT + '/AS_s{}', 'AT': OUT + '/AT_s{}', 'SpS': OUT + '/SpS_s{}', 'AN': OUT + '/AN_s{}', 'Sp1': 'C:/tscmp/out/ext_r53_r54/Sp1_s{}',
         'A1': 'C:/tscmp/out/ext_r43/A1_s{}', 'A0': 'C:/tscmp/out/todos/A_s{}', 'LSTM': 'C:/tscmp/out/todos_comparadores/LSTM_s{}', 'GRU': 'C:/tscmp/out/todos_comparadores/GRU_s{}'}
NUEVAS = ('A1R', 'AS', 'AT', 'SpS', 'AN')
PARAM = {**V.PARAMETROS}


def ruta(m, s):
    return RUTAS[m].format(s)


def validar_fin(m, s):
    """Como evaluar_r64.validar_fin (auditado): FIN, pesos, epocas 24..80 consecutivas y finitas, regla de parada reconstruida, filas de parada y escalado, 14 hilos."""
    d = ruta(m, s); mal = []
    try: fin = json.load(open(d + '/FIN.json', encoding='utf-8'))
    except Exception as e: return [f'FIN ilegible: {e}']
    if fin.get('variante') != m or fin.get('semilla') != s: mal.append('variante/semilla distintas')
    if fin.get('parametros') != PARAM[m]: mal.append('parametros distintos')
    if fin.get('hilos') != 14: mal.append(f"hilos {fin.get('hilos')} != 14")
    if fin.get('dias_entrenamiento') != 204 or fin.get('dias_validacion') != 28: mal.append('dias distintos de 204/28')
    if not os.path.exists(d + '/pesos.pt'): mal.append('falta pesos.pt'); return mal
    if fin.get('sha256_pesos') != hashlib.sha256(open(d + '/pesos.pt', 'rb').read()).hexdigest(): mal.append('hash de pesos no coincide con FIN')
    h = fin.get('historial', []); n = len(h)
    if not 24 <= n <= 80: mal.append(f'{n} epocas fuera de 24..80'); return mal
    if n != fin.get('epocas_hechas') or [e.get('ep') for e in h] != list(range(1, n + 1)): mal.append('epocas no consecutivas o recuento distinto'); return mal
    if not all(all(np.isfinite(e.get(k, np.nan)) for k in ('loss_tr', 'bce_val', 'auc_val')) for e in h): mal.append('historial con valores no finitos'); return mal
    mejor, ep_mejor, ref_mat, sin, motivo = 1e9, None, 1e9, 0, None
    for e in h:
        lv = e['bce_val']
        if lv < mejor: mejor, ep_mejor = lv, e['ep']
        if lv < ref_mat - 1e-4: ref_mat, sin = lv, 0
        else: sin += 1
        if e['ep'] >= 24 and sin >= 10: motivo = 'paciencia'; break
    if motivo is None and n == 80: motivo = 'tope'
    if motivo is None or e['ep'] != n: mal.append('la regla de parada reconstruida no coincide con el historial')
    if fin.get('motivo_parada') != motivo: mal.append(f"motivo {fin.get('motivo_parada')} != reconstruido {motivo}")
    if fin.get('mejor_epoca') != ep_mejor or fin.get('bce_val_mejor') != mejor: mal.append('mejor epoca o BCE minima no coinciden con el historial')
    try:
        fv = np.load(d + '/filas_validacion.npy'); es = np.load(d + '/escalado.npz'); er = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz')
        if not (np.array_equal(fv, np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy')) and np.allclose(es['mu'], er['mu'], rtol=1e-6, atol=0) and np.allclose(es['sd'], er['sd'], rtol=1e-6, atol=0)): mal.append('filas de parada o escalado (mu/sd) distintos')
    except Exception as e: mal.append(f'filas/escalado ilegibles: {e}')
    return mal


def todas_invalidas():
    mal = {f'{m}_s{s}': validar_fin(m, s) for m in NUEVAS + ('Sp1',) for s in SEMS}; return {k: p for k, p in mal.items() if p}


def categoria(d, ic, fav, des):
    if d >= MARGEN and ic[0] > 0 and fav >= 4: return 'MEJORA CONSISTENTE CON ESTIMACION >= MARGEN'
    if d > 0 and ic[0] > 0 and fav >= 4: return 'MEJORA CONSISTENTE CON ESTIMACION < MARGEN'
    if d < 0 and ic[1] < 0 and des >= 4: return 'PERJUICIO CONSISTENTE'
    return 'INCONCLUSO'


def construir(m):
    if m in ('LSTM', 'GRU'): return CP.hacer_comparador(m)
    if m == 'A0': return V43.hacer_red('A0')
    return V.hacer_red(m)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'validar':                                                  # valida las corridas SIN abrir la reserva
        mal = todas_invalidas(); print('VALIDAS' if not mal else f'INVALIDAS {mal}'); sys.exit(0 if not mal else 1)
    if len(sys.argv) > 1 and sys.argv[1] == 'validar_sp1':                                              # las 5 Sp1 de R54 (entrenadas despues de R77) deben ser validas antes de evaluar
        mal = {f'Sp1_s{s}': validar_fin('Sp1', s) for s in SEMS}; mal = {k: p for k, p in mal.items() if p}
        print('SP1_VALIDAS' if not mal else f'SP1_INVALIDAS {mal}'); sys.exit(0 if not mal else 1)
    hilos = int(sys.argv[1]) if len(sys.argv) > 1 else 8; torch.set_num_threads(hilos); os.environ['OMP_NUM_THREADS'] = str(hilos)
    if not SE.verificar(): sys.exit('SELLO ROTO: no se evalua')
    mal = todas_invalidas()
    if mal: sys.exit(f'CAMPANA INCOMPLETA O INVALIDA: {mal} -> no se evalua')
    falt = [f'{m}_s{s}' for m in ('A1', 'A0', 'LSTM', 'GRU') for s in SEMS if not (os.path.exists(ruta(m, s) + '/pesos.pt') and os.path.exists(ruta(m, s) + '/FIN.json'))]
    if falt or not os.path.exists('C:/tscmp/out/todos_comparadores/GBM6/modelo.joblib'): sys.exit(f'FALTAN DESCRIPTIVOS: {falt}')
    if os.path.exists(f'{OUT}/EVALUACION_R77.json'): sys.exit('YA EXISTE EVALUACION_R77.json: la reserva se abre UNA sola vez')
    import rutas
    if os.environ.get('TSLIF_RAIZ') or rutas.RAIZ != 'C:/tscmp' or os.path.exists('C:/tscmp/logs_cloud/seg_fase0/LISTADO_GLOBAL_FASE0.json'): sys.exit('ABORTA_PANEL')
    e_ref = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz')
    if os.path.exists(f'{OUT}/STOP_ALL'): sys.exit('STOP_ALL presente: no se evalua')
    try: fd = os.open(f'{OUT}/RESERVA_ABIERTA', os.O_CREAT | os.O_EXCL | os.O_WRONLY)                  # marca persistente y exclusiva ANTES de leer etiquetas
    except FileExistsError: sys.exit('RESERVA_ABIERTA ya existe: la reserva ya se abrio una vez; no se repite automaticamente (decidir a mano)')
    os.write(fd, time.strftime('%d/%m/%Y %H:%M:%S').encode()); os.close(fd)
    E.HASTA = '2024-01-13'
    X, S, nom, cand, dd, tr, va = E.cargar(); assert int(S['t'].max()) <= T_MAX_MS
    fe = np.load(PR.SALIDA)
    if not np.array_equal(fe, PR.reserva(S, nom, cand, dd, va)): sys.exit('RESERVA NO COINCIDE CON LA SELLADA')
    TM.aplicar_escalado(X, e_ref['mu'], e_ref['sd'], TM.CLIP_Z, en_sitio=True)
    y = S['Y'][fe].astype(np.float64); dias = np.unique(dd[fe]); dpos = np.searchsorted(dias, dd[fe]); nd = len(dias); log('reserva', len(fe), '| dias', nd)
    if any(len(np.unique(y[dpos == k])) < 2 for k in range(nd)): sys.exit('algun dia de la reserva tiene una sola clase; no se emite veredicto')
    pred, hashes, auc, bcs = {}, {}, {}, {}
    for m in NUEVAS + ('Sp1', 'A1', 'A0', 'LSTM', 'GRU'):
        for s in SEMS:
            rp = ruta(m, s) + '/pesos.pt'; hashes[f'{m}_s{s}'] = hashlib.sha256(open(rp, 'rb').read()).hexdigest()
            red = construir(m); red.load_state_dict(torch.load(rp, map_location='cpu'), strict=True)
            p = TM.predecir(red, X, fe, 32); pred[(m, s)] = p; auc[(m, s)] = TM.auc(y, p); bcs[(m, s)] = E43.bce(y, p); log(m, s, 'AUC', round(auc[(m, s)], 5))
    import joblib
    gb = joblib.load('C:/tscmp/out/todos_comparadores/GBM6/modelo.joblib'); p_gb = gb.predict_proba(X[fe])[:, 1]; auc_gb = TM.auc(y, p_gb)
    if not all(np.isfinite(p).all() for p in pred.values()) or not np.isfinite(p_gb).all() or not np.isfinite(list(auc.values()) + [auc_gb]).all() or not np.isfinite(list(bcs.values())).all(): sys.exit('FALLO NUMERICO: fallo tecnico, no se clasifica')
    preps = {k: TM.preparar_auc(pred[k].astype(np.float64), y) for k in pred}; preps['GBM6'] = TM.preparar_auc(p_gb.astype(np.float64), y)
    log('bootstrap bloques 2 dias', B_PRINC); R = E43.boot(preps, dpos, nd, 2, B_PRINC, SEM_BOOT)
    R1 = E43.boot(preps, dpos, nd, 1, B_SENS, SEM_BOOT + 1); R4 = E43.boot(preps, dpos, nd, 4, B_SENS, SEM_BOOT + 4)
    if not all(np.isfinite(v).all() for RR in (R, R1, R4) for v in RR.values()): sys.exit('FALLO NUMERICO en las replicas bootstrap: fallo tecnico, no se clasifica')
    pct = lambda v, q: float(np.percentile(v, q))
    A = lambda m, s: auc[(m, s)]
    def contraste(f_pt, f_rep):
        ps = [f_pt(A, s) for s in SEMS]; d = float(np.mean(ps)); fav, des = int(sum(x > 0 for x in ps)), int(sum(x < 0 for x in ps))
        rv, r1, r4 = (np.mean([f_rep(RR, s) for s in SEMS], 0) for RR in (R, R1, R4))
        return {'estimacion': d, 'por_semilla': ps, 'ic99': [pct(rv, Q), pct(rv, 100 - Q)], 'ic95_informativo': [pct(rv, 2.5), pct(rv, 97.5)],
                'sens_bloques_1d_ic99': [pct(r1, Q), pct(r1, 100 - Q)], 'sens_bloques_4d_ic99': [pct(r4, Q), pct(r4, 100 - Q)], 'semillas_favorables': fav, 'semillas_desfavorables': des,
                'ic_programa_14_contrastes_99_642857': [pct(rv, Q_PROGRAMA), pct(rv, 100 - Q_PROGRAMA)]}
    RK = lambda RR, m, s: RR[(m, s)]
    c1 = contraste(lambda A, s: A('AS', s) - A('A1R', s), lambda RR, s: RK(RR, 'AS', s) - RK(RR, 'A1R', s))
    c2 = contraste(lambda A, s: A('AS', s) - A('AT', s), lambda RR, s: RK(RR, 'AS', s) - RK(RR, 'AT', s))
    c3 = contraste(lambda A, s: A('AS', s) - A('SpS', s), lambda RR, s: RK(RR, 'AS', s) - RK(RR, 'SpS', s))
    c4 = contraste(lambda A, s: (A('AS', s) - A('A1R', s)) - (A('SpS', s) - A('Sp1', s)), lambda RR, s: (RK(RR, 'AS', s) - RK(RR, 'A1R', s)) - (RK(RR, 'SpS', s) - RK(RR, 'Sp1', s)))
    c5 = contraste(lambda A, s: A('AN', s) - A('A1R', s), lambda RR, s: RK(RR, 'AN', s) - RK(RR, 'A1R', s))
    c1['clasificacion'] = categoria(c1['estimacion'], c1['ic99'], c1['semillas_favorables'], c1['semillas_desfavorables'])
    c5['clasificacion'] = categoria(c5['estimacion'], c5['ic99'], c5['semillas_favorables'], c5['semillas_desfavorables'])
    for c in (c2, c3, c4): c['favorable'] = bool(c['ic99'][0] > 0 and c['semillas_favorables'] >= 4)
    if c1['clasificacion'] == 'MEJORA CONSISTENTE CON ESTIMACION >= MARGEN' and all(c['favorable'] for c in (c2, c3, c4)): concl = 'MEJORA ATRIBUIBLE A LA ATENCION'
    elif c1['clasificacion'].startswith('MEJORA'): concl = 'MEJORA ARQUITECTONICA SIN ATRIBUCION A LA ATENCION'
    else: concl = c1['clasificacion']
    desc = {}
    for nomc, a, b in (('A1R_menos_A1_R43', 'A1R', 'A1'), ('AS_menos_A0', 'AS', 'A0'), ('A1R_menos_A0', 'A1R', 'A0'), ('LSTM_menos_AS', 'LSTM', 'AS'), ('GRU_menos_AS', 'GRU', 'AS'), ('AT_menos_A1R', 'AT', 'A1R'), ('SpS_menos_Sp1', 'SpS', 'Sp1'), ('AN_menos_A0', 'AN', 'A0'), ('LSTM_menos_AN', 'LSTM', 'AN'), ('AN_menos_AS', 'AN', 'AS')):
        q = [auc[(a, s)] - auc[(b, s)] for s in SEMS]; r_ = np.mean([R[(a, s)] - R[(b, s)] for s in SEMS], 0); desc[nomc] = {'estimacion': float(np.mean(q)), 'por_semilla': q, 'ic95': [pct(r_, 2.5), pct(r_, 97.5)]}
    q = [auc_gb - auc[('AS', s)] for s in SEMS]; r_ = np.mean([R['GBM6'] - R[('AS', s)] for s in SEMS], 0); desc['GBM6_menos_AS'] = {'estimacion': float(np.mean(q)), 'por_semilla': q, 'ic95': [pct(r_, 2.5), pct(r_, 97.5)]}
    res = {'protocolo': '00_protocolo_r77.md', 'filas_reserva': int(len(fe)), 'dias': int(nd), 'fechas': [str(x) for x in nom[dias]], 'margen_practico': MARGEN, 'nivel_ic': 99.0,
           'auc_por_modelo_semilla': {f'{m}_s{s}': auc[(m, s)] for (m, s) in auc}, 'auc_GBM6': auc_gb, 'bce_por_modelo_semilla': {f'{m}_s{s}': bcs[(m, s)] for (m, s) in bcs},
           'auc_ensamble_5': {m: float(TM.auc(y, np.mean([pred[(m, s)] for s in SEMS], 0))) for m in NUEVAS + ('Sp1', 'A1', 'A0', 'LSTM', 'GRU')}, 'sha256_pesos': hashes,
           'C1_G_AS_menos_A1R': c1, 'C2_AS_menos_AT': c2, 'C3_AS_menos_SpS': c3, 'C4_interaccion_G_menos_SpS_menos_Sp1': c4, 'conclusion': concl,
           'C5_GN_AN_menos_A1R': c5, 'conclusion_AN': c5['clasificacion'] + ' (entrada no lineal; sin atribucion a la atencion: no hay control SpN)',
           'delta_bce_medio_AS_menos_A1R': float(np.mean([bcs[('AS', s)] - bcs[('A1R', s)] for s in SEMS])), 'descriptivos_sin_decision': desc}
    json.dump(res, open(f'{OUT}/EVALUACION_R77.json.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False, allow_nan=False); os.replace(f'{OUT}/EVALUACION_R77.json.tmp', f'{OUT}/EVALUACION_R77.json')
    print(json.dumps({k: res[k] for k in ('C1_G_AS_menos_A1R', 'conclusion', 'C5_GN_AN_menos_A1R', 'conclusion_AN')}, indent=1, ensure_ascii=False))
    log('EVALUACION_FIN sha256 EVALUACION_R77.json =', SE.sha(f'{OUT}/EVALUACION_R77.json'))
