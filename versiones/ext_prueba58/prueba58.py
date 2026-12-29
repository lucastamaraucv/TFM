"""RG y comparadores en las 200 000 filas de los 58 días de prueba (00_regla.md). No entrena nada.
Uso: prueba58.py rejilla ensayo|real <procesos> ; preparar ensayo|real ; evaluar ensayo|real ; sellar
ensayo = días de validación (<= 13/01/2024): tiene que reproducir los datos y las puntuaciones ya guardados. real = 58 días; exige el sello."""
import sys, os, json, time, hashlib, math
sys.path[:0] = ['C:/tscmp/ext_rg_tiempo', 'C:/tscmp/ext_rg_tesis', 'C:/tscmp/ext_micro', 'C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx', 'C:/tscmp/ext_r77_pg1', 'C:/tscmp/src', 'C:/tscmp/codigo/cloud', 'C:/tscmp/codigo/web_monitor']
if not __debug__: raise SystemExit('Prohibido ejecutar con optimización')
os.environ.update(SEG='X21.npy', FINO='fino2.npy')
import numpy as np
AQ, O, PM, NKF = 'C:/tscmp/ext_prueba58', 'C:/tscmp/out/ext_prueba58', 'C:/datos_tslif/micro_prep', 864_001
BASE = 'C:/datos_tslif/micro_prueba58'; REJ = {'ensayo': 'C:/datos_tslif/micro100', 'real': BASE + '/micro100'}; DES = {'ensayo': '2023-12-12', 'real': '2024-01-15'}; HAS = {'ensayo': '2024-01-13', 'real': '2024-03-30'}
SEM, SEMT, B, SB = (101, 102, 103, 104, 105), (20261022, 20262022, 20263022, 20264022, 20265022), 10_000, 20261201
NP = {'RG': 57819, 'RG-Sp': 57803, 'RG-R': 54531, 'RG-S': 38945, 'RG-B': 52051, 'GRU2eg': 38121, 'LSTM2eg': 39803}; NT = {'A': 21197, 'S': 16525, 'Sp': 20733}; TAB = ('GBM4', 'GBM6', 'ET', 'LOG')
REGLA = {'RG-Sp': .0005, 'RG-R': .0005, 'GRU2eg': .001}
lg = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as g:
        for b in iter(lambda: g.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def ruta(n, s):
    if n in NT: return f'C:/tscmp/out/ext_tesis100/{n}_s{s}/pesos.pt'
    a = f'C:/tscmp/out/ext_micro/fin_{n}_s{s}.pt'; b = f'C:/tscmp/out/ext_rg_tesis/fin_{n}_s{s}.pt'; assert os.path.exists(a) != os.path.exists(b), (n, s); return a if os.path.exists(a) else b


def entradas():
    F = [AQ + '/00_regla.md', AQ + '/prueba58.py'] + [f'C:/tscmp/ext_micro/{x}.py' for x in ('construir_micro', 'datos_micro', 'preparar_micro', 'preparar_fino2', 'preparar_seg', 'red_micro', 'recurrente', 'entrenar_micro')] + ['C:/tscmp/ext_rg_tesis/redes_rg.py', 'C:/tscmp/ext_rg_tesis/redes_rg2.py', 'C:/tscmp/ext_rg_tiempo/evaluar_tiempo.py', 'C:/tscmp/ext_cs/evaluar_cs.py', 'C:/tscmp/src/brazos.py', 'C:/tscmp/ext_r77_pg1/entrenar_r77.py', 'C:/tscmp/out/todos/ENSAMBLES_FILAS_R83.npz', 'C:/tscmp/out/todos/A_s20261022/escalado.npz', PM + '/x21.json', PM + '/fino2.json', PM + '/qf.npy', PM + '/filas_fin.npz']
    return {f: sha(f) for f in F + [ruta(n, s) for n in NP for s in SEM] + [ruta(n, s) for n in NT for s in SEMT] + [f'C:/tscmp/out/ext_rg_tesis/tab_{t}.joblib' for t in TAB]}


def sellado():
    M = json.load(open(AQ + '/SELLO.json', encoding='utf-8')); mal = [f for f, h in M['archivos'].items() if sha(f) != h]; assert not mal, ('cambiaron', mal); return M


def _dia(a):
    import construir_micro as CM; CM.HASTA, CM.SAL = a[1], a[2]; return CM.dia(a[0])


def dias_de(m):
    import glob; d = sorted(os.path.basename(f)[:10] for c in ('seg_fase0', 'seg_impares') for f in glob.glob(f'C:/datos_tslif/{c}/*.npz')); d = [x for x in d if DES[m] <= x <= HAS[m]]; assert len(d) == len(set(d)) == {'ensayo': 28, 'real': 58}[m], len(d); return d


def rejilla(m, np_):
    from multiprocessing import Pool; L = dias_de(m); S = REJ[m]
    if m == 'ensayo': S = BASE + '/ensayo_rejilla'; L = L[::14]
    else: sellado()
    os.makedirs(S, exist_ok=True)
    with Pool(np_, maxtasksperchild=8) as p:
        for i, r in enumerate(p.imap_unordered(_dia, [(d, HAS[m], S) for d in L])): lg(i + 1, len(L), r)
    if m == 'ensayo':
        for d in L: assert np.array_equal(np.load(f'{S}/{d}.npy'), np.load(f'{REJ[m]}/{d}.npy'), equal_nan=True), d
        lg('REJILLA_IGUAL', L)
    lg('FIN_REJILLA')


def preparar(m):
    import entrenar_r77 as E, tia1s_modelo as TM, datos_micro as D; from preparar_fino2 import canales2; from preparar_seg import seg
    if m == 'real': sellado(); E.HASTA = HAS[m]; E.T_MAX_MS = 1_711_843_200_000          # 31/03/2024 00:00 UTC
    L = dias_de(m); SAL = f'{BASE}/{m}'; os.makedirs(SAL, exist_ok=True); X, S, nom, cand, dd, *_ = E.cargar(); nom = np.asarray(nom); d0 = int(np.flatnonzero(nom >= DES[m])[0]); assert nom[d0:].tolist() == L, 'días distintos'; a = int(np.searchsorted(dd, d0)); assert (np.diff(dd) >= 0).all()
    q = np.load(PM + '/filas_fin.npz', allow_pickle=True); w = np.load(PM + '/filas.npz', allow_pickle=True); e = np.load('C:/tscmp/out/todos/A_s20261022/escalado.npz')
    if m == 'real':
        z = np.load('C:/tscmp/out/todos/ENSAMBLES_FILAS_R83.npz'); fe = np.flatnonzero(cand & (dd >= d0)); f = np.sort(np.random.default_rng(SB).choice(fe, 200_000, replace=False)); assert np.array_equal(f, z['filas']) and np.array_equal(S['Y'][f], z['etiquetas']) and np.array_equal(dd[f], z['dias']) and len(fe) == 2_190_986, 'las filas no son las del análisis principal'
        n0 = len(q['dd']) - 1; assert n0 < a and np.array_equal(q['dd'][:n0], dd[:n0]) and np.array_equal(q['Y'][:n0], S['Y'][:n0], equal_nan=True), 'el panel de entrenamiento no coincide'   # la última fila del panel corto es la medianoche del 14/01, que en el completo pertenece a ese día
    else: f = np.load('C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); assert np.array_equal(f, q['fm']) and (f >= a).all()
    kf = (dd[a:] - d0).astype(np.int64)*NKF + 10*D.g_de(S, np.arange(a, len(dd))); Xr = X[a:].copy(); del X; Y, dl = S['Y'][a:], (dd[a:] - d0); d1 = S['d1'][a:]
    np.save(SAL + '/X10t.npy', TM.aplicar_escalado(Xr, e['mu'], e['sd'], TM.CLIP_Z)); W = np.empty((len(Xr), 21), np.float32); W[:, :10] = TM.aplicar_escalado(Xr, w['mu'], w['sd'], TM.CLIP_Z)
    j1, j2 = json.load(open(PM + '/x21.json')), json.load(open(PM + '/fino2.json')); m1, s1, m2, s2 = (np.array(j[k]) for j in (j1, j2) for k in ('media', 'desv')); m2, s2 = m2.astype(np.float32), s2.astype(np.float32); lim = np.searchsorted(dl, np.arange(len(L) + 1)); F = np.lib.format.open_memmap(SAL + '/fino2.npy', 'w+', np.float16, (len(L)*NKF, 14)); fl = f - a; err = 0
    for d, n in enumerate(L):
        A = np.load(f'{REJ[m]}/{n}.npy'); u, v = lim[d], lim[d + 1]; W[u:v, 10:] = np.clip(np.nan_to_num((seg(A)[(kf[u:v] - d*NKF)//10] - m1)/s1), -6, 6); F[d*NKF:(d + 1)*NKF] = np.clip(np.nan_to_num((canales2(A) - m2)/s2), -6, 6)
        g = fl[(fl >= u) & (fl < v)]; k = kf[g] - d*NKF; dm = A[k + 10, 0] - A[k, 0]; err += int((np.sign(dm) > 0).astype(int).__ne__((Y[g] > 0).astype(int)).sum())   # la etiqueta se reproduce desde la rejilla
    assert err == 0, ('etiquetas distintas', err); F.flush(); np.save(SAL + '/X21.npy', W); np.savez(SAL + '/filas_fin.npz', Y=Y, dd=dl, kf=kf, nom=np.array(L), q9=q['q9'], ft=fl[:1], fp=fl[:1], fm=fl); c = {'filas': len(fl), 'dias': len(np.unique(dl[fl])), 'inicio': a, 'etiquetas_distintas': err}
    if m == 'ensayo':
        X0, F0 = np.load(PM + '/X21.npy', mmap_mode='r'), np.load(PM + '/fino2.npy', mmap_mode='r'); r = np.sort(np.random.default_rng(0).choice(len(W), 400_000, replace=False)); c['X21_igual'] = float(np.abs(W[r] - np.asarray(X0[r + a])).max()); c['fino2_igual'] = max(float(np.abs(np.asarray(F[d*NKF:(d + 1)*NKF], np.float32) - np.asarray(F0[(d + d0)*NKF:(d + d0 + 1)*NKF], np.float32)).max()) for d in range(0, len(L), 3)); assert c['X21_igual'] < 1e-5 and c['fino2_igual'] == 0 and np.array_equal(kf + d0*NKF, q['kf'][a:]), c
    json.dump(c, open(f'{SAL}/LISTO.json', 'w'), indent=1); lg('PREPARADO', m, c)


def tabla(P, m, D, f):
    import datos_micro as DM; out = None
    for d in np.unique(D.dd[f]):
        i = np.flatnonzero(D.dd[f] == d); R, _ = DM.resumenes(np.load(f'{REJ[m]}/{D.nom[d]}.npy'), (D.kf[f[i]] - int(d)*NKF)//10)
        if out is None: out = np.empty((len(f), 21 + R.shape[1]), np.float32)
        out[i, :21] = D.X[f[i]]; out[i, 21:] = np.nan_to_num(R)
    return out


def evaluar(m):
    import torch, joblib, red_micro as RM, redes_rg, redes_rg2, entrenar_micro as T, tia1s_modelo as TM, brazos as BZ, evaluar_tiempo as EV; from evaluar_cs import matriz_dias
    torch.set_num_threads(int(os.environ.get('HILOS', 12))); EN = m == 'ensayo'; P = f'{BASE}/{m}'; SAL = f'{O}/{"ENSAYO" if EN else "RESULTADO"}.json'; t0 = time.time(); sig = lambda z: 1/(1 + np.exp(-z.astype(np.float64)))
    if not EN:
        assert not os.path.exists(SAL), 'ya evaluado'; M = sellado(); g = os.open(O + '/CERROJO.json', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(g, json.dumps({'inicio': time.strftime('%d/%m/%Y %H:%M:%S'), 'sello': sha(AQ + '/SELLO.json')}).encode()); os.close(g)
    T.P, T.FIL = P, 'filas_fin.npz'; D = T.Datos(); D.ne1 = 21; f = D.fm; y = D.Y[f].astype(np.float64); ya = np.load('C:/tscmp/out/ext_micro/EVALUACION_FINAL_pred.npz'); R = {}; pes = {}; RM.CapaRG.forward = EV.fw
    for n in NP:
        for s in SEM:
            red = RM.CATALOGO[n](D.q9); assert sum(p.numel() for p in red.parameters()) == NP[n], n; red.load_state_dict(torch.load(ruta(n, s), map_location='cpu'), strict=True)
            if EN and not (n in ('RG', 'RG-R', 'GRU2eg') and s <= 103): continue           # en el ensayo solo se puntúan las redes que ya se habían puntuado en esas filas
            z = T.predecir(red, D, f)['z']; assert np.isfinite(z).all(); R[n, s] = sig(z)
            if EN: k = {'RG': 'red', 'RG-R': 'gemela', 'GRU2eg': 'gru'}[n]; e = float(np.abs(z - ya[f'{k}_s{s}']).max()); lg(n, s, 'diferencia máxima con lo guardado', e); assert e < 1e-3
            elif n == 'RG':
                v = {'aprendidos': float(TM.auc(y, z))}
                for w in ('copia', 'uniformes', 'permutados'):
                    g = f[:20_000] if w == 'copia' else f; EV.MODO.update(A=w, g=torch.Generator().manual_seed(s), err=0., suma=0.); zz = T.predecir(red, D, g)['z']; EV.MODO['A'] = None; assert EV.MODO['err'] < 1e-6 and EV.MODO['suma'] < 1e-4
                    if w == 'copia': assert np.abs(zz - z[:20_000]).max() < 1e-4
                    else: v[w] = float(TM.auc(y, zz))
                pes[s] = v
            if not EN: lg(n, s, 'puntuada', round(time.time() - t0), 's')
    XT, FI, KF, X21 = np.load(P + '/X10t.npy'), D.W, D.kf, D.X; v0 = TM.ventanas
    def ventanas(X, fin, T_): w = np.asarray(fin)[:, None] + np.arange(-T_ + 1, 1)[None]; return torch.from_numpy(np.concatenate([X[w], np.asarray(X21[w])[..., 10:], np.asarray(FI[KF[w][..., None] + np.arange(-9, 1)]).reshape(*w.shape, 140).astype(np.float32)], -1))
    TM.ventanas = ventanas; ev = json.load(open('C:/tscmp/out/ext_tesis100/EVALUACION_todas.json'))['auc']
    for n in NT:
        for s in SEMT:
            red = BZ.hacer_red(n, 32, 161); assert sum(p.numel() for p in red.parameters()) == NT[n], n; red.load_state_dict(torch.load(ruta(n, s), map_location='cpu'), strict=True)
            if EN and s != SEMT[0]: continue
            R[n + '100', s] = TM.predecir(red, XT, f, 32).astype(np.float64); assert np.isfinite(R[n + '100', s]).all()
            if EN: a = float(TM.auc(y, R[n + '100', s])); lg(n + '100', s, a, 'guardada', ev[f'{n}_s{s}']); assert abs(a - ev[f'{n}_s{s}']) < 1e-6
            else: lg(n + '100', s, 'puntuada', round(time.time() - t0), 's')
    TM.ventanas = v0
    if EN: q = np.load(PM + '/filas_fin.npz', allow_pickle=True); a0 = json.load(open(P + '/LISTO.json'))['inicio']; ft = q['fp'] - a0; yt = D.Y[ft]
    else: ft, yt = f, y
    TA = tabla(P, m, D, ft)
    for n in TAB:
        p = joblib.load(f'C:/tscmp/out/ext_rg_tesis/tab_{n}.joblib').predict_proba(TA)[:, 1].astype(np.float64)
        if EN: a = float(TM.auc(yt, p)); g = json.load(open(f'C:/tscmp/out/ext_rg_tesis/tab_{n}.json'))['auc_parada']; lg(n, a, 'guardada', g); assert abs(a - g) < 1e-9
        else: R[n, 0] = p; lg(n, 'puntuado')
    if EN: json.dump({'ENSAYO_OK': True, 'min': round((time.time() - t0)/60, 1)}, open(SAL, 'w')); lg('ENSAYO_OK', round((time.time() - t0)/60, 1), 'min'); return
    z0 = np.load('C:/tscmp/out/todos/ENSAMBLES_FILAS_R83.npz'); assert np.array_equal(z0['etiquetas'], D.Y[f]); R['A0', 0] = z0['atencion'].astype(np.float64); R['OBI', 0] = np.asarray(D.X[f][:, 4]).astype(np.float64); assert abs(TM.auc(y, R['A0', 0]) - .81908) < 6e-6 and abs(TM.auc(y, R['OBI', 0]) - .80240) < 2e-5
    resumen(R, D, f, y, pes, SAL, O + '/predicciones.npz', t0); lg('FIN_PRUEBA58')


def resumen(R, D, f, y, pes, SAL, PRED, t0, nd0=58):
    import tia1s_modelo as TM; from evaluar_cs import matriz_dias
    MULT = {n: SEM for n in NP} | {n + '100': SEMT for n in NT}; UNI = ('A0', 'OBI') + TAB
    for n, S_ in MULT.items(): R[n, 'ens'] = np.mean([R[n, s] for s in S_], 0)
    np.savez_compressed(PRED, f=f, **{f'{n}_{s}': v.astype(np.float32) for (n, s), v in R.items()})
    dias = np.unique(D.dd[f]); nd = len(dias); assert nd == nd0; dp = np.searchsorted(dias, D.dd[f]); cal = np.array([(np.datetime64(D.nom[d]) - np.datetime64(D.nom[dias[0]])).astype(int) for d in dias])//7; ub = np.unique(cal); r1, r2 = np.random.default_rng(SB), np.random.default_rng(SB)
    W1 = np.stack([np.bincount(r1.integers(0, nd, nd), minlength=nd) for _ in range(B)]).astype(float); W2 = np.stack([np.bincount(r2.integers(0, len(ub), len(ub)), minlength=len(ub))[np.searchsorted(ub, cal)] for _ in range(B)]).astype(float); a, G1, G2 = {}, {}, {}
    for k, p in R.items():
        U, u1, u0 = matriz_dias(p, y, dp, nd); a[k] = float(TM.auc(y, p)); h = lambda W: ((W @ U)*W).sum(1)/((W @ u1)*(W @ u0)); G1[k], G2[k] = h(W1), h(W2); assert abs(U.sum()/(u1.sum()*u0.sum()) - a[k]) < 1e-9
    q = lambda d, *p: [float(v) for v in np.percentile(d, p)]; K = {}
    for n, u in REGLA.items():
        d = [a['RG', s] - a[n, s] for s in SEM]; g = np.mean([G1['RG', s] - G1[n, s] for s in SEM], 0); g2 = np.mean([G2['RG', s] - G2[n, s] for s in SEM], 0); ic = q(g, 5/6, 100 - 5/6); K[n] = {'media': float(np.mean(d)), 'por_semilla': d, 'favorables': sum(x > 0 for x in d), 'ic98_33': ic, 'ic95': q(g, 2.5, 97.5), 'ic95_bloques_7d': q(g2, 2.5, 97.5), 'margen': u, 'SUPERA': bool(np.mean(d) >= u and sum(x > 0 for x in d) >= 4 and ic[0] > 0)}
    cab = lambda n: (n, 'ens') if n in MULT else (n, 0); DE = {n: {'ensamble RG': a['RG', 'ens'], 'rival': a[cab(n)], 'dif': a['RG', 'ens'] - a[cab(n)], 'ic95': q(G1['RG', 'ens'] - G1[cab(n)], 2.5, 97.5), 'ic95_bloques_7d': q(G2['RG', 'ens'] - G2[cab(n)], 2.5, 97.5)} for n in (*MULT, *UNI) if n != 'RG'}
    BL = {n: [float(TM.auc(y[cal[dp] == b], R['RG', 'ens'][cal[dp] == b]) - TM.auc(y[cal[dp] == b], R[cab(n)][cal[dp] == b])) for b in ub] for n in ('A0', 'RG-Sp', 'RG-R', 'GRU2eg', 'S100')}; dia = {n: int(sum(TM.auc(y[dp == d], R['RG', 'ens'][dp == d]) > TM.auc(y[dp == d], R[cab(n)][dp == d]) for d in range(nd))) for n in ('A0', 'RG-Sp', 'RG-R', 'GRU2eg', 'S100')}
    RR = {'filas': len(f), 'dias': nd, 'auc_ensamble': {n: a[n, 'ens'] for n in MULT} | {n: a[n, 0] for n in UNI}, 'auc_media': {n: float(np.mean([a[n, s] for s in S_])) for n, S_ in MULT.items()}, 'auc_por_semilla': {n: [a[n, s] for s in S_] for n, S_ in MULT.items()}, 'ic95_auc_RG': q(G1['RG', 'ens'], 2.5, 97.5), 'con_regla': K, 'descriptivo_ensambles': DE, 'bloques_7_dias': BL, 'filas_por_bloque': [int((cal[dp] == b).sum()) for b in ub], 'primer_dia_de_bloque': [str(D.nom[dias[np.flatnonzero(cal == b)[0]]]) for b in ub], 'dias_a_favor_de_58': dia, 'pesos_RG': pes, 'exactitud': {n: float(((R[cab(n)] >= .5) == (y > .5)).mean()) for n in (*MULT, 'A0', *TAB)}, 'min': round((time.time() - t0)/60, 1), 'hora': time.strftime('%d/%m/%Y %H:%M:%S')}
    json.dump(RR, open(SAL + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); os.replace(SAL + '.tmp', SAL); print(json.dumps({k: RR[k] for k in ('auc_ensamble', 'auc_media', 'con_regla', 'descriptivo_ensambles', 'bloques_7_dias', 'dias_a_favor_de_58', 'pesos_RG')}, indent=1, ensure_ascii=False))


def ensayo_resumen():
    """Solo prueba las cuentas: filas de validación, etiquetas y puntuaciones inventadas."""
    import types; z = np.load(f'{BASE}/ensayo/filas_fin.npz', allow_pickle=True); D = types.SimpleNamespace(dd=z['dd'], nom=z['nom']); f = z['fm']; r = np.random.default_rng(1); y = r.integers(0, 2, len(f)).astype(float); R = {(n, s): 1/(1 + np.exp(-(r.normal(size=len(f)) + .5*y))) for n in NP for s in SEM} | {(n + '100', s): r.random(len(f)) for n in NT for s in SEMT} | {(n, 0): r.random(len(f)) for n in ('A0', 'OBI', *TAB)}
    resumen(R, D, f, y, {101: {'aprendidos': .5}}, O + '/ENSAYO_CUENTAS.json', O + '/ENSAYO_CUENTAS.npz', time.time(), 28); j = json.load(open(O + '/ENSAYO_CUENTAS.json', encoding='utf-8')); import tia1s_modelo as TM; w = TM.bootstrap_dias({'a': R['RG', 'ens'], 'b': R['A0', 0]}, y, D.dd[f], 200, SB, ref='a'); lg('comparar con la rutina del análisis principal (200 sorteos)', w['dif_b_ic'], j['descriptivo_ensambles']['A0']['ic95']); lg('CUENTAS_OK')


if __name__ == '__main__':
    o, m = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else ''); assert o in ('sellar', 'cuentas') or m in ('ensayo', 'real')
    if o == 'sellar':
        assert json.load(open(O + '/ENSAYO.json'))['ENSAYO_OK'] and not os.path.exists(AQ + '/SELLO.json'); json.dump({'hora': time.strftime('%d/%m/%Y %H:%M:%S'), 'archivos': entradas()}, open(AQ + '/SELLO.json', 'w', encoding='utf-8'), indent=1); lg('SELLADO', sha(AQ + '/SELLO.json')[:16], 'regla', sha(AQ + '/00_regla.md')[:16])
    elif o == 'cuentas': ensayo_resumen()
    elif o == 'rejilla': rejilla(m, int(sys.argv[3]))
    elif o == 'preparar': preparar(m)
    else: evaluar(m)
