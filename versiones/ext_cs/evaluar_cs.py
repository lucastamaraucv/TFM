"""Evaluacion de TS-LIF-CTX-S (protocolo 00_protocolo_cs.md). Cada modo se ejecuta UNA vez.
  evaluar_cs.py cribado   2 semillas, 119 386 filas, reglas de avance
  evaluar_cs.py final     5 semillas, 200 000 filas de R43, cuatro contrastes, bootstrap circular de 2 dias (14 bloques), 10 000 replicas, semilla 20270302"""
import sys, os, json, hashlib
sys.path[:0] = ['C:/tscmp/ext_cs', 'C:/tscmp/ext_ctx']
import numpy as np, torch
import comun_cs as K, entrenar_cs as CS, red_cs as N, entrenar_ctx as C, tia1s_modelo as TM, entrenar_r77 as E, evaluar_r43 as V43, variantes_r43 as V, comparadores as CP, sellar_cs as SE
SEMILLA_BOOT, B = 20270302, 10_000; PROPIAS = tuple(N.MODOS); O = 'C:/tscmp/out/'
RUTA = lambda m, s: O + {'A0': 'todos/A', 'A1': 'ext_r43/A1', 'LSTM48': 'todos_comparadores/LSTM'}.get(m, 'ext_ctx/' + m) + f'_s{s}' if m not in PROPIAS else f'{CS.OUT}/{m}_s{s}'
def hacer(m): return N.hacer(m, np.load(CS.FQ)) if m in PROPIAS else V.hacer_red(m) if m in ('A0', 'A1') else CP.hacer_comparador('LSTM') if m == 'LSTM48' else C.hacer(m, np.load('C:/tscmp/ext_ctx/cuantiles_ctx.npy'))


class Interv(torch.nn.Module):
    def __init__(self, red, **k): super().__init__(); self.red, self.k = red, k
    def forward(self, x): return self.red(x, **self.k)


def tasas(red, X, f):
    """Actividad de las dos capas del presente: media, neuronas mudas (<0,01) y saturadas (>0,99)."""
    red.eval(); T1, T2 = [], []
    with torch.no_grad():
        for j in range(0, len(f), 4096): red.presente(torch.from_numpy(X[f[j:j+4096]])); T1.append(red._esp[1].mean(-1).sum(0)); T2.append(red._esp[2].mean(-1).sum(0))
    r = {}
    for n, t in (('P1', sum(T1)/len(f)), ('P2', sum(T2)/len(f))): r |= {f'tasa_{n}': float(t.mean()), f'mudas_{n}': int((t < .01).sum()), f'saturadas_{n}': int((t > .99).sum())}
    return r


def matriz_dias(p, y, dp, nd):
    """U[i, j] = pares (subida del dia i, bajada del dia j) bien ordenados, con empates a 1/2. La AUC con pesos por dia es w'Uw / (w'n1 * w'n0), exacta."""
    o, g, yo = TM.preparar_auc(np.asarray(p, np.float64), y); d = dp[o]; ng = int(g[-1]) + 1; U = np.empty((nd, nd)); pos = yo == 1
    for j in range(nd):
        c = np.bincount(g, (d == j) & ~pos, ng); v = np.cumsum(c) - .5*c; U[:, j] = np.bincount(d[pos], v[g[pos]], nd)
    return U, np.bincount(d[pos], minlength=nd).astype(float), np.bincount(d[~pos], minlength=nd).astype(float)


def boot(P, y, dp, nd, tam, B, semilla):
    """Mismos sorteos que evaluar_r43.boot; solo cambia la forma de calcular cada AUC."""
    rng = np.random.default_rng(semilla); nb = nd//tam if nd % tam == 0 else int(np.ceil(nd/tam)); cob = np.stack([(np.arange(nd) - s) % nd < tam for s in range(nd)]).astype(np.int64)
    W = np.stack([cob[rng.integers(0, nd, nb)].sum(0) for _ in range(B)]).astype(float); R = {}
    for k, p in P.items(): U, a, b = matriz_dias(p, y, dp, nd); R[k] = ((W @ U)*W).sum(1)/((W @ a)*(W @ b))
    return R


def veredicto(R):
    """Aplica las reglas selladas a las metricas ya guardadas. Umbrales sin redondear."""
    if R['modo'] == 'cribado':
        d, z = R['diferencias'], [R['auditoria'][f'CS_s{s}'] for s in C.SEMS[:2]]; med = lambda n: float(np.mean(d[n]))
        k = {'media CS-A1 >= 0,001': med('A1') >= .001, 'CS-A1 positiva en ambas': min(d['A1']) > 0, 'media CS-CTX >= -0,002': med('CTX') >= -.002, 'media CS-CS-R >= -0,001': med('CS-R') >= -.001, 'std lambda >= 0,03 en ambas': min(v['std_lambda'] for v in z) >= .03, 'rms delta >= 0,03 en ambas': min(v['rms_delta'] for v in z) >= .03}
        return {'reglas': k, 'AMPLIA_A_5_SEMILLAS': bool(all(k.values()))}
    A1, EB, ER, PR = (R['contrastes'][n] for n in ('CS-A1 (parejas)', 'CS-CS-B (ensamble)', 'CS-CS-R (ensamble)', 'CTX-CS (parejas)')); par = R['descriptivos']['CS-CS-R (parejas)']
    k = {'CS-A1 >= 0,001, 4/5 y limite inferior > 0': A1['media'] >= .001 and A1['favorables'] >= 4 and A1['ic98_75'][0] > 0, 'CS-CS-B limite inferior > 0': EB['ic98_75'][0] > 0, 'CS-CS-R limite inferior > -0,0005': ER['ic98_75'][0] > -.0005, 'CTX-CS <= 0,0015': PR['media'] <= .0015}
    return {'candidatura': k, 'ES_CANDIDATA': bool(all(k.values())), 'afirmaciones': {'la atencion temporal mejora a promediar el pasado, y al menos 0,0005': EB['ic98_75'][0] > 0 and EB['dif'] >= .0005, 'elegir por contenido mejora a los pesos fijos': ER['ic98_75'][0] > 0 and ER['dif'] >= .0005 and par['favorables'] >= 4, 'no inferior a CTX en 0,0005': PR['ic98_75'][1] < .0005}}


if __name__ == '__main__':
    modo = sys.argv[1]; assert modo in ('cribado', 'final'); torch.set_num_threads(4); SAL = f'{CS.OUT}/EVALUACION_{modo}.json'; assert not os.path.exists(SAL), 'ya evaluado'
    if not SE.verificar(): sys.exit(4)
    ent = K.entradas(modo, CS.OUT); previas = {'cribado': ('sintetico',), 'final': ('sintetico', 'cribado')}[modo]                    # todas las corridas validas ANTES de puntuar nada
    if not all(K.decision(p) for p in previas): sys.exit('ABORTA: falta una decision favorable anterior')
    sem = C.SEMS[:2] if modo == 'cribado' else C.SEMS; MOD = PROPIAS + (('CTX', 'A1') if modo == 'cribado' else ('CTX', 'CTX-R', 'A1', 'A0', 'LSTM48', 'LSTM36-P')); falt = [RUTA(m, s) for m in MOD for s in sem if not (os.path.exists(RUTA(m, s) + '/pesos.pt') and os.path.exists(RUTA(m, s) + '/FIN.json'))]
    if falt: sys.exit(f'FALTAN {falt}')
    X, S, nom, cand, dd, tr, va = E.cargar(); e = np.load(O + 'todos/A_s20261022/escalado.npz'); TM.aplicar_escalado(X, e['mu'], e['sd'], TM.CLIP_Z, en_sitio=True)
    f = np.load('C:/tscmp/ext_ctx/indices_cribado_ctx.npy' if modo == 'cribado' else 'C:/tscmp/ext_r43/indices_evaluacion_r43.npy'); y = S['Y'][f].astype(np.float64); f_va = np.flatnonzero(cand & np.isin(dd, va)); dias = np.unique(dd[f]); dp = np.searchsorted(dias, dd[f])
    assert np.isin(f, f_va).all() and len(f) == len(np.unique(f)) == (119386 if modo == 'cribado' else 200000) and len(dias) == 28 and np.intersect1d(f, np.load(O + 'todos/A_s20261022/filas_validacion.npy')).size == 0
    pr, a, bc, h, aud = {}, {}, {}, {}, {}
    for m in MOD:
        for s in sem:
            r = hacer(m); rp = RUTA(m, s) + '/pesos.pt'; k = f'{m}_s{s}'; h[k] = hashlib.sha256(open(rp, 'rb').read()).hexdigest()
            assert m not in PROPIAS or h[k] == ent[k]['pesos'], k
            r.load_state_dict(torch.load(rp, map_location='cpu'), strict=True); pr[m, s] = TM.predecir(r, X, f, C.T); assert np.isfinite(pr[m, s]).all(); a[m, s] = TM.auc(y, pr[m, s]); bc[k] = V43.bce(y, pr[m, s])
            if m in PROPIAS or m == 'CTX': aud[k] = C.auditar(r, X, f, y) | (tasas(r, X, f) if m in PROPIAS else {})
            if m == 'CS' and modo == 'final': pr['CS pesos uniformes', s] = TM.predecir(Interv(r, pesos='uniformes'), X, f, C.T); pr['CS lambda media', s] = TM.predecir(Interv(r, lam=aud[k]['media_lambda']), X, f, C.T); pr['CS solo z0', s] = TM.predecir(Interv(r, lam=0.), X, f, C.T)
            print(k, round(a[m, s], 5), {i: round(v, 4) for i, v in aud.get(k, {}).items()}, flush=True)
    for m, s in pr: a.setdefault((m, s), TM.auc(y, pr[m, s]))
    TOD = list(dict.fromkeys(m for m, _ in pr)); D = lambda m, n: [a[m, s] - a[n, s] for s in sem]
    R = {'manifiesto': K.manifiesto(), 'entradas': ent, 'modo': modo, 'filas': len(f), 'auc': {f'{m}_s{s}': v for (m, s), v in a.items()}, 'auc_media': {m: float(np.mean([a[m, s] for s in sem])) for m in TOD}, 'bce': bc, 'auditoria': aud, 'sha256_pesos': h}
    if modo == 'cribado':
        R['diferencias'] = {n: D('CS', n) for n in ('A1', 'CTX', 'CS-R', 'CS-B')}
    else:
        for m in MOD: pr['ens ' + m, 0] = np.mean([pr[m, s].astype(np.float64) for s in sem], 0)
        G = boot(pr, y, dp, 28, 2, B, SEMILLA_BOOT); assert all(np.isfinite(v).all() for v in G.values()); R['auc_ensamble_5'] = {m: float(TM.auc(y, pr['ens ' + m, 0])) for m in MOD}; pc = lambda d, *q: [float(v) for v in np.percentile(d, q)]
        def par(m, n): d = np.mean([G[m, s] - G[n, s] for s in sem], 0); return {'media': float(np.mean(D(m, n))), 'por_semilla': D(m, n), 'favorables': int(sum(x > 0 for x in D(m, n))), 'ic95': pc(d, 2.5, 97.5), 'ic98_75': pc(d, .625, 99.375)}
        def ens(m, n): d = G['ens ' + m, 0] - G['ens ' + n, 0]; return {'dif': R['auc_ensamble_5'][m] - R['auc_ensamble_5'][n], 'ic95': pc(d, 2.5, 97.5), 'ic98_75': pc(d, .625, 99.375)}
        c = {'CS-A1 (parejas)': par('CS', 'A1'), 'CS-CS-B (ensamble)': ens('CS', 'CS-B'), 'CS-CS-R (ensamble)': ens('CS', 'CS-R'), 'CTX-CS (parejas)': par('CTX', 'CS')}
        R['contrastes'] = c; R['descriptivos'] = {f'CS-{n} (parejas)': par('CS', n) for n in TOD if n not in ('CS', 'A1', 'CTX')} | {'CTX-CS (ensamble)': ens('CTX', 'CS'), 'CS-LSTM48 (ensamble)': ens('CS', 'LSTM48')}
    R |= veredicto(R)
    K.guardar(SAL, R); print(json.dumps({k: R[k] for k in R if k in ('auc_media', 'auc_ensamble_5', 'diferencias', 'reglas', 'AMPLIA_A_5_SEMILLAS', 'contrastes', 'candidatura', 'ES_CANDIDATA', 'afirmaciones')}, indent=1, ensure_ascii=False))
