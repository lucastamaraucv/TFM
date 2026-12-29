"""R64: evaluacion fijada en 00_protocolo_r64_atencion_retardo.md. Una sola apertura de la reserva nueva (indices_reserva_r64.npy, sellada antes de entrenar). Solo archivos <= 2024-01-13.
Contraste primario UNICO: Delta = media_s[AUC(AR_s) - AUC(A0_s)]; IC 95 % por bootstrap circular pareado de bloques de 2 dias observados, 10 000 replicas, semilla 20261228;
categorias como R53 (prerregistro R53/R54) + EFECTO PRACTICAMENTE PEQUENO si el IC 95 completo queda dentro de (-0,0005; +0,0005). Descriptivos sin decision: LSTM - A0, A0 con sim = 0
(pesos de A0 congelados en la atencion AR), BCE, ensambles. Uso: python -B -X utf8 evaluar_r64.py [hilos] | python evaluar_r64.py validar"""
import sys, os, json, hashlib, time
sys.path[:0] = ['C:/tscmp/ext_r64_ar', 'C:/tscmp/ext_r43', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
import numpy as np, torch
import tia1s_modelo as TM
import evaluar_r43 as E43
import entrenar_r43 as E
import comparadores as CP
import variantes_r64 as V
import sellar_r64 as SE
SEMS = E43.SEMS; MARGEN, B_PRINC, SEM_RESERVA, SEM_BOOT, N_RES, T_MAX_MS = 0.0005, 10_000, 20261227, 20261228, 200_000, 1_705_190_400_000
OUT = 'C:/tscmp/out/ext_r64_ar'; log = lambda *s: print(time.strftime('%H:%M:%S'), *s, flush=True)
RUTAS = {'A0': 'C:/tscmp/out/todos/A_s{}', 'LSTM': 'C:/tscmp/out/todos_comparadores/LSTM_s{}', 'AR': OUT + '/AR_s{}'}


def ruta(m, s):
    return RUTAS[m].format(s)


def validar_fin(m, s):
    """Igual que evaluar_r53_r54.validar_fin (auditado en las rondas 58-60): FIN, pesos, epocas 24..80 consecutivas y finitas, regla de parada reconstruida, filas de parada y escalado."""
    d = ruta(m, s); mal = []
    try: fin = json.load(open(d + '/FIN.json', encoding='utf-8'))
    except Exception as e: return [f'FIN ilegible: {e}']
    if fin.get('variante') != m or fin.get('semilla') != s: mal.append('variante/semilla distintas')
    if fin.get('parametros') != V.PARAMETROS[m]: mal.append('parametros distintos')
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


def exigir_panel_sellado():
    import rutas
    if os.environ.get('TSLIF_RAIZ') or rutas.RAIZ != 'C:/tscmp' or os.path.exists('C:/tscmp/logs_cloud/seg_fase0/LISTADO_GLOBAL_FASE0.json'):
        raise SystemExit('ABORTA_PANEL: TSLIF_RAIZ definida, raiz efectiva distinta de C:/tscmp o listado externo presente')


def clasificar(d, ic, fav, des):
    if d >= MARGEN and ic[0] > 0 and fav >= 4: return 'MEJORA CONSISTENTE CON ESTIMACION >= MARGEN'
    if d > 0 and ic[0] > 0 and fav >= 4: return 'MEJORA CONSISTENTE CON ESTIMACION < MARGEN'
    if d < 0 and ic[1] < 0 and des >= 4: return 'PERJUICIO CONSISTENTE'
    return 'INCONCLUSO'


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'validar':                                              # valida las corridas SIN abrir la reserva
        mal = {f'AR_s{s}': validar_fin('AR', s) for s in SEMS}; mal = {k: p for k, p in mal.items() if p}
        print('VALIDAS' if not mal else f'INVALIDAS {mal}'); sys.exit(0 if not mal else 1)
    hilos = int(sys.argv[1]) if len(sys.argv) > 1 else 8; torch.set_num_threads(hilos)
    if not SE.verificar(): sys.exit('SELLO ROTO: no se evalua')
    falt = lambda m: [f'{m}_s{s}' for s in SEMS if not (os.path.exists(ruta(m, s) + '/pesos.pt') and os.path.exists(ruta(m, s) + '/FIN.json'))]
    if falt('A0') or falt('LSTM'): sys.exit(f'FALTAN CONTROLES: {falt("A0") + falt("LSTM")}')
    inval = {f'AR_s{s}': validar_fin('AR', s) for s in SEMS}; inval = {k: v for k, v in inval.items() if v}
    if inval: sys.exit(f'CAMPANA INCOMPLETA O INVALIDA: {inval} -> no se evalua')
    if os.path.exists(f'{OUT}/EVALUACION_R64.json'): sys.exit('YA EXISTE EVALUACION_R64.json: la reserva se abre UNA sola vez')
    e_ref = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz'); f_ref = np.load('C:/tscmp/out/todos/A_s20261022/filas_validacion.npy')
    for q in SEMS:
        e_q = np.load(f'C:/tscmp/out/todos/A_s{q}/escalado.npz')
        if not (np.array_equal(np.load(f'C:/tscmp/out/todos/A_s{q}/filas_validacion.npy'), f_ref) and np.allclose(e_q['mu'], e_ref['mu'], rtol=1e-6, atol=0) and np.allclose(e_q['sd'], e_ref['sd'], rtol=1e-6, atol=0)):
            sys.exit(f'CONTROL A_s{q}: filas de parada o escalado distintos -> no se emite veredicto')
    exigir_panel_sellado()
    try: fd = os.open(f'{OUT}/RESERVA_ABIERTA', os.O_CREAT | os.O_EXCL | os.O_WRONLY)              # marca persistente y exclusiva ANTES de leer etiquetas
    except FileExistsError: sys.exit('RESERVA_ABIERTA ya existe: la reserva ya se abrio una vez; no se repite automaticamente (decidir a mano)')
    os.write(fd, time.strftime('%d/%m/%Y %H:%M:%S').encode()); os.close(fd)
    E.HASTA = '2024-01-13'
    X, S, nom, cand, dd, tr, va = E.cargar(); assert int(S['t'].max()) <= T_MAX_MS
    TM.aplicar_escalado(X, e_ref['mu'], e_ref['sd'], TM.CLIP_Z, en_sitio=True)
    f_va = np.flatnonzero(cand & np.isin(dd, va)); f43 = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); f54 = np.load('C:/tscmp/ext_r53_r54/indices_reserva_r53_r54.npy')
    disp = np.setdiff1d(np.setdiff1d(np.setdiff1d(f_va, f_ref), f43), f54); fe = np.load('C:/tscmp/ext_r64_ar/indices_reserva_r64.npy')
    if not np.array_equal(fe, np.sort(np.random.default_rng(SEM_RESERVA).choice(disp, N_RES, replace=False))) or any(np.intersect1d(fe, z).size for z in (f_ref, f43, f54)):
        sys.exit('RESERVA NO COINCIDE CON LA SELLADA')
    y = S['Y'][fe].astype(np.float64); dias = np.unique(dd[fe]); dpos = np.searchsorted(dias, dd[fe]); nd = len(dias); log('reserva', len(fe), '| dias', nd)
    if any(len(np.unique(y[dpos == k])) < 2 for k in range(nd)): sys.exit('algun dia de la reserva tiene una sola clase; no se emite veredicto')
    pred, hashes, auc, bcs = {}, {}, {}, {}
    for m in ('A0', 'AR', 'LSTM', 'A0sim0'):
        for s in SEMS:
            src = 'A0' if m == 'A0sim0' else m; rp = ruta(src, s) + '/pesos.pt'; hashes[f'{m}_s{s}'] = hashlib.sha256(open(rp, 'rb').read()).hexdigest(); est = torch.load(rp, map_location='cpu')
            if m == 'A0sim0': red = V.a0_sin_similitud(est)
            else: red = CP.hacer_comparador('LSTM') if m == 'LSTM' else V.hacer_red(m); red.load_state_dict(est, strict=True)
            p = TM.predecir(red, X, fe, 32); pred[(m, s)] = p; auc[(m, s)] = TM.auc(y, p); bcs[(m, s)] = E43.bce(y, p); log(m, s, 'AUC', round(auc[(m, s)], 5))
    if not all(np.isfinite(p).all() for p in pred.values()) or not all(np.isfinite(list(auc.values()))) or not all(np.isfinite(list(bcs.values()))): sys.exit('FALLO NUMERICO: fallo tecnico, no se clasifica')
    preps = {k: TM.preparar_auc(pred[k].astype(np.float64), y) for k in pred}
    log('bootstrap bloques 2 dias', B_PRINC); R = E43.boot(preps, dpos, nd, 2, B_PRINC, SEM_BOOT)
    if not all(np.isfinite(v).all() for v in R.values()): sys.exit('FALLO NUMERICO en las replicas bootstrap: fallo tecnico, no se clasifica')
    pct = lambda v, q: float(np.percentile(v, q))
    ps = [auc[('AR', s)] - auc[('A0', s)] for s in SEMS]; rv = np.mean([R[('AR', s)] - R[('A0', s)] for s in SEMS], 0); ic = [pct(rv, 2.5), pct(rv, 97.5)]; d = float(np.mean(ps))
    if not np.isfinite(ic).all(): sys.exit('FALLO NUMERICO en el intervalo')
    fav, des = int(sum(x > 0 for x in ps)), int(sum(x < 0 for x in ps))
    desc = {}
    for nomc, a, b in (('LSTM_menos_A0', 'LSTM', 'A0'), ('A0sim0_menos_A0', 'A0sim0', 'A0'), ('AR_menos_A0sim0', 'AR', 'A0sim0')):
        q = [auc[(a, s)] - auc[(b, s)] for s in SEMS]; r_ = np.mean([R[(a, s)] - R[(b, s)] for s in SEMS], 0); desc[nomc] = {'estimacion': float(np.mean(q)), 'por_semilla': q, 'ic95': [pct(r_, 2.5), pct(r_, 97.5)]}
    res = {'protocolo': '00_protocolo_r64_atencion_retardo.md', 'filas_reserva': int(len(fe)), 'dias': int(nd), 'fechas': [str(x) for x in nom[dias]], 'margen_practico': MARGEN,
           'auc_por_modelo_semilla': {f'{m}_s{s}': auc[(m, s)] for (m, s) in auc}, 'bce_por_modelo_semilla': {f'{m}_s{s}': bcs[(m, s)] for (m, s) in bcs},
           'auc_ensamble_5': {m: float(TM.auc(y, np.mean([pred[(m, s)] for s in SEMS], 0))) for m in ('A0', 'AR', 'LSTM', 'A0sim0')}, 'sha256_pesos': hashes,
           'primario_AR_menos_A0': {'delta_medio_auc': d, 'por_semilla': ps, 'ic95': ic, 'semillas_favorables': fav, 'semillas_desfavorables': des, 'clasificacion': clasificar(d, ic, fav, des),
                                    'efecto_practicamente_pequeno': bool(-MARGEN < ic[0] and ic[1] < MARGEN), 'delta_bce_medio': float(np.mean([bcs[('AR', s)] - bcs[('A0', s)] for s in SEMS]))},
           'descriptivos_sin_decision': desc}
    json.dump(res, open(f'{OUT}/EVALUACION_R64.json.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False, allow_nan=False); os.replace(f'{OUT}/EVALUACION_R64.json.tmp', f'{OUT}/EVALUACION_R64.json')
    print(json.dumps(res['primario_AR_menos_A0'], indent=1, ensure_ascii=False))
    log('EVALUACION_FIN sha256 EVALUACION_R64.json =', SE.sha(f'{OUT}/EVALUACION_R64.json'))
